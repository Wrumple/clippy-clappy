//! Pictures as ink: outlines and flat colours, so a drawing can be drawn stroke by stroke.
//!
//! The pictures are the ones Windows ships: every colour glyph of Segoe UI Emoji is a stack of
//! outlines, each with one flat colour (the font's COLR version 0 layers). Nothing is downloaded
//! and no model is asked, so "draw a cat" starts within a frame or two.

use std::sync::OnceLock;
use tiny_skia::{
    Color, FillRule, LineCap, LineJoin, Paint, Path, PathBuilder, PixmapMut, Stroke, Transform,
};

pub type Rgb = (u8, u8, u8);
pub type Pt = (f32, f32);

/// One flat-coloured part of a picture: closed outlines that are filled, or an open pen line.
#[derive(Clone, Debug)]
pub struct Part {
    pub lines: Vec<Vec<Pt>>,
    pub rgba: [u8; 4],
    /// `None`: filled. `Some(w)`: a pen line `w` wide, in the picture's own units.
    pub pen: Option<f32>,
}

/// A picture in its own units: x right, y down, from (0, 0) to `size`.
#[derive(Clone, Debug, Default)]
pub struct Sketch {
    pub parts: Vec<Part>,
    pub size: Pt,
}

/// How long one picture takes: its outline is drawn, then its colours come in.
pub const DRAW_MS: f32 = 420.0;
const FILL_FROM_MS: f32 = 260.0;
const FILL_MS: f32 = 220.0;
/// The next picture of a scene starts this long after the one before.
pub const NEXT_MS: f32 = 130.0;

fn read16(d: &[u8], at: usize) -> Option<usize> {
    Some(usize::from(u16::from_be_bytes(d.get(at..at + 2)?.try_into().ok()?)))
}

fn read32(d: &[u8], at: usize) -> Option<usize> {
    usize::try_from(u32::from_be_bytes(d.get(at..at + 4)?.try_into().ok()?)).ok()
}

/// A font's bytes, read whole once and kept (a mapped file would hold the font open).
struct FontFile {
    data: Vec<u8>,
}

impl FontFile {
    fn open(name: &str) -> Option<Self> {
        let dir = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
        let data = std::fs::read(std::path::Path::new(&dir).join("Fonts").join(name)).ok()?;
        ttf_parser::Face::parse(&data, 0).ok()?;
        Some(Self { data })
    }

    fn face(&self) -> Option<ttf_parser::Face<'_>> {
        ttf_parser::Face::parse(&self.data, 0).ok()
    }
}

fn emoji_font() -> Option<&'static FontFile> {
    static FONT: OnceLock<Option<FontFile>> = OnceLock::new();
    FONT.get_or_init(|| FontFile::open("seguiemj.ttf")).as_ref()
}

fn hand_font() -> Option<&'static FontFile> {
    static FONT: OnceLock<Option<FontFile>> = OnceLock::new();
    FONT.get_or_init(|| FontFile::open("segoepr.ttf").or_else(|| FontFile::open("segoeui.ttf")))
        .as_ref()
}

/// The coloured layers of a glyph, back to front: (glyph, colour).
fn colour_layers(face: &ttf_parser::Face<'_>, glyph: u16) -> Option<Vec<(u16, [u8; 4])>> {
    let raw = face.raw_face();
    let colr = raw.table(ttf_parser::Tag::from_bytes(b"COLR"))?;
    let cpal = raw.table(ttf_parser::Tag::from_bytes(b"CPAL"))?;
    let (count, bases, layers) = (read16(colr, 2)?, read32(colr, 4)?, read32(colr, 8)?);
    let id = |i: usize| read16(colr, bases + 6 * i);
    let (mut lo, mut hi) = (0usize, count);
    while lo < hi {
        let mid = usize::midpoint(lo, hi);
        if id(mid)? < usize::from(glyph) { lo = mid + 1 } else { hi = mid }
    }
    if lo >= count || id(lo)? != usize::from(glyph) {
        return None;
    }
    let (first, n) = (read16(colr, bases + 6 * lo + 2)?, read16(colr, bases + 6 * lo + 4)?);
    let (colours, start) = (read32(cpal, 8)?, read16(cpal, 12)?);
    (first..first + n)
        .map(|i| {
            let layer = u16::try_from(read16(colr, layers + 4 * i)?).ok()?;
            let entry = read16(colr, layers + 4 * i + 2)?;
            let rgba = if entry == 0xFFFF {
                [30, 30, 30, 255]
            } else {
                let at = colours + 4 * (start + entry);
                let c = cpal.get(at..at + 4)?; // blue, green, red, alpha
                [c[2], c[1], c[0], c[3]]
            };
            Some((layer, rgba))
        })
        .collect()
}

/// A glyph's outline as short straight lines, moved by (dx, dy) and turned y-down.
struct Outline {
    dx: f32,
    dy: f32,
    lines: Vec<Vec<Pt>>,
}

impl Outline {
    fn at(&self, x: f32, y: f32) -> Pt {
        (x + self.dx, self.dy - y)
    }
    fn last(&self) -> Pt {
        self.lines.last().and_then(|l| l.last()).copied().unwrap_or_default()
    }
    fn push(&mut self, p: Pt) {
        if let Some(l) = self.lines.last_mut() {
            l.push(p);
        }
    }
}

const CURVE_STEPS: i32 = 7;

impl ttf_parser::OutlineBuilder for Outline {
    fn move_to(&mut self, x: f32, y: f32) {
        let p = self.at(x, y);
        self.lines.push(vec![p]);
    }
    fn line_to(&mut self, x: f32, y: f32) {
        let p = self.at(x, y);
        self.push(p);
    }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let (a, b, c) = (self.last(), self.at(x1, y1), self.at(x, y));
        for i in 1..=CURVE_STEPS {
            let t = i as f32 / CURVE_STEPS as f32;
            let (u, v, w) = ((1.0 - t) * (1.0 - t), 2.0 * t * (1.0 - t), t * t);
            self.push((u * a.0 + v * b.0 + w * c.0, u * a.1 + v * b.1 + w * c.1));
        }
    }
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let (a, b, c, d) = (self.last(), self.at(x1, y1), self.at(x2, y2), self.at(x, y));
        for i in 1..=CURVE_STEPS {
            let t = i as f32 / CURVE_STEPS as f32;
            let s = 1.0 - t;
            let (k0, k1, k2, k3) = (s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t);
            self.push((
                k0 * a.0 + k1 * b.0 + k2 * c.0 + k3 * d.0,
                k0 * a.1 + k1 * b.1 + k2 * c.1 + k3 * d.1,
            ));
        }
    }
    fn close(&mut self) {
        if let Some(l) = self.lines.last_mut()
            && let Some(&first) = l.first()
        {
            l.push(first);
        }
    }
}

/// Move the parts so they start at (0, 0), and measure them.
fn trimmed(mut parts: Vec<Part>) -> Option<Sketch> {
    let all = || parts.iter().flat_map(|p| p.lines.iter().flatten());
    let (mut l, mut t, mut r, mut b) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for &(x, y) in all() {
        (l, t, r, b) = (l.min(x), t.min(y), r.max(x), b.max(y));
    }
    if r <= l || b <= t {
        return None;
    }
    for p in parts.iter_mut().flat_map(|p| p.lines.iter_mut().flatten()) {
        *p = (p.0 - l, p.1 - t);
    }
    Some(Sketch { parts, size: (r - l, b - t) })
}

/// The picture Windows has for `c`, 1 unit tall. `None`: it has none in colour.
pub fn picture(c: char) -> Option<Sketch> {
    let face = emoji_font()?.face()?;
    let glyph = face.glyph_index(c)?;
    let mut parts = Vec::new();
    for (id, rgba) in colour_layers(&face, glyph.0)? {
        let mut o = Outline { dx: 0.0, dy: 0.0, lines: Vec::new() };
        if face.outline_glyph(ttf_parser::GlyphId(id), &mut o).is_some() && rgba[3] > 0 {
            parts.push(Part { lines: o.lines, rgba, pen: None });
        }
    }
    Some(trimmed(parts)?.scaled_to_height(1.0))
}

/// Handwritten words, 1 unit tall. `None`: nothing in them can be written.
pub fn words(text: &str, rgb: Rgb) -> Option<Sketch> {
    let face = hand_font()?.face()?;
    let (mut x, mut parts) = (0.0f32, Vec::new());
    for c in text.chars() {
        let Some(glyph) = face.glyph_index(c) else { continue };
        let mut o = Outline { dx: x, dy: 0.0, lines: Vec::new() };
        if face.outline_glyph(glyph, &mut o).is_some() {
            parts.push(Part { lines: o.lines, rgba: [rgb.0, rgb.1, rgb.2, 255], pen: None });
        }
        x += f32::from(face.glyph_hor_advance(glyph).unwrap_or(0));
    }
    Some(trimmed(parts)?.scaled_to_height(1.0))
}

fn hsl(rgb: [f32; 3]) -> [f32; 3] {
    let (max, min) = (rgb[0].max(rgb[1]).max(rgb[2]), rgb[0].min(rgb[1]).min(rgb[2]));
    let (l, d) = (f32::midpoint(max, min), max - min);
    if d < 1e-4 {
        return [0.0, 0.0, l];
    }
    let s = d / (1.0 - (2.0 * l - 1.0).abs()).max(1e-4);
    let h = if max == rgb[0] {
        ((rgb[1] - rgb[2]) / d).rem_euclid(6.0)
    } else if max == rgb[1] {
        (rgb[2] - rgb[0]) / d + 2.0
    } else {
        (rgb[0] - rgb[1]) / d + 4.0
    };
    [h * 60.0, s.min(1.0), l]
}

fn rgb_of([h, s, l]: [f32; 3]) -> [f32; 3] {
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = l - c / 2.0;
    let (r, g, b) = match (h / 60.0) as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    [r + m, g + m, b + m]
}

impl Sketch {
    fn map(mut self, f: impl Fn(Pt) -> Pt, size: Pt, pen: f32) -> Self {
        for part in &mut self.parts {
            for p in part.lines.iter_mut().flatten() {
                *p = f(*p);
            }
            if let Some(w) = part.pen.as_mut() {
                *w *= pen;
            }
        }
        self.size = size;
        self
    }

    pub fn scaled(self, k: f32) -> Self {
        let size = (self.size.0 * k, self.size.1 * k);
        self.map(|p| (p.0 * k, p.1 * k), size, k)
    }

    pub fn scaled_to_height(self, h: f32) -> Self {
        let k = h / self.size.1.max(1e-6);
        self.scaled(k)
    }

    pub fn moved(self, dx: f32, dy: f32) -> Self {
        let size = self.size;
        self.map(|p| (p.0 + dx, p.1 + dy), size, 1.0)
    }

    /// Painted another colour: the coloured layers take the new hue, the near-white and
    /// near-black ones (eyes, outlines, highlights) stay.
    pub fn tinted(mut self, to: Rgb) -> Self {
        let f = |c: u8| f32::from(c) / 255.0;
        let want = hsl([f(to.0), f(to.1), f(to.2)]);
        for part in &mut self.parts {
            let [r, g, b, _] = part.rgba;
            let [_, s, l] = hsl([f(r), f(g), f(b)]);
            if s < 0.12 && !(0.25..0.9).contains(&l) {
                continue;
            }
            let grey = want[1] < 0.08; // "a black cat", "a white horse"
            let light = if grey { (want[2] * 0.75 + l * 0.25).clamp(0.08, 0.96) } else { l.clamp(0.28, 0.78) };
            let out = rgb_of([want[0], if grey { 0.0 } else { s.max(0.55) }, light]);
            for (at, v) in out.iter().enumerate() {
                part.rgba[at] = (v * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
        self
    }
}

fn path_of(lines: &[Vec<Pt>], k: f32, at: Pt) -> Option<Path> {
    let mut pb = PathBuilder::new();
    for l in lines {
        for (i, &(x, y)) in l.iter().enumerate() {
            let (x, y) = (at.0 + x * k, at.1 + y * k);
            if i == 0 { pb.move_to(x, y) } else { pb.line_to(x, y) }
        }
    }
    pb.finish()
}

/// The first `share` of a line's length (0..=1): what the pen has drawn so far.
pub fn part_of_line(line: &[Pt], share: f32) -> Vec<Pt> {
    if share >= 1.0 {
        return line.to_vec();
    }
    let len = |a: Pt, b: Pt| (a.0 - b.0).hypot(a.1 - b.1);
    let total: f32 = line.windows(2).map(|w| len(w[0], w[1])).sum();
    let mut left = total * share.max(0.0);
    let mut out: Vec<Pt> = line.first().copied().into_iter().collect();
    for w in line.windows(2) {
        let d = len(w[0], w[1]);
        if d >= left {
            if left > 0.0 {
                let t = left / d;
                out.push((w[0].0 + (w[1].0 - w[0].0) * t, w[0].1 + (w[1].1 - w[0].1) * t));
            }
            break;
        }
        left -= d;
        out.push(w[1]);
    }
    out
}

/// Slow at the end, as a hand is.
pub fn ease(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    1.0 - (1.0 - t).powi(3)
}

fn paint(rgba: [u8; 4], alpha: f32, bgra: bool) -> Paint<'static> {
    let (r, b) = if bgra { (rgba[2], rgba[0]) } else { (rgba[0], rgba[2]) };
    let mut p = Paint { anti_alias: true, ..Paint::default() };
    let a = (f32::from(rgba[3]) * alpha.clamp(0.0, 1.0)).round() as u8;
    p.set_color(Color::from_rgba8(r, rgba[1], b, a));
    p
}

fn stroke(width: f32) -> Stroke {
    Stroke { width, line_cap: LineCap::Round, line_join: LineJoin::Round, ..Stroke::default() }
}

/// How `sketch` is drawn at one moment.
#[derive(Clone, Copy)]
pub struct Look {
    /// Screen pixels per unit, and where (0, 0) goes.
    pub k: f32,
    pub at: Pt,
    /// Milliseconds since its first stroke; `f32::MAX` = finished.
    pub ms: f32,
    /// 1 = there, 0 = gone.
    pub alpha: f32,
    /// The pixels are blue first (a screen layer), not red first (a PNG).
    pub bgra: bool,
}

/// Draw a picture as far as it has come. A light edge goes round it, so it stands out on any
/// window behind it.
pub fn draw(pm: &mut PixmapMut<'_>, sketch: &Sketch, look: Look) {
    let id = Transform::identity();
    let line = ease(look.ms / DRAW_MS);
    let fill = ((look.ms - FILL_FROM_MS) / FILL_MS).clamp(0.0, 1.0);
    let px = (sketch.size.1 * look.k / 200.0).clamp(1.2, 4.0);
    if fill > 0.0 {
        let halo = paint([255, 255, 255, 255], fill * look.alpha, look.bgra);
        for part in &sketch.parts {
            if let Some(p) = path_of(&part.lines, look.k, look.at) {
                let w = part.pen.map_or(0.0, |w| w * look.k);
                pm.stroke_path(&p, &halo, &stroke(w + px * 4.0), id, None);
            }
        }
    }
    for part in &sketch.parts {
        if let Some(w) = part.pen {
            let lines: Vec<Vec<Pt>> = part.lines.iter().map(|l| part_of_line(l, line)).collect();
            if let Some(p) = path_of(&lines, look.k, look.at) {
                pm.stroke_path(&p, &paint(part.rgba, look.alpha, look.bgra), &stroke(w * look.k), id, None);
            }
        } else if fill > 0.0
            && let Some(p) = path_of(&part.lines, look.k, look.at)
        {
            pm.fill_path(&p, &paint(part.rgba, fill * look.alpha, look.bgra), FillRule::Winding, id, None);
        }
    }
    // the pen: every outline in its own colour, going as the colours come in
    if fill < 1.0 {
        for part in sketch.parts.iter().filter(|p| p.pen.is_none()) {
            let lines: Vec<Vec<Pt>> = part.lines.iter().map(|l| part_of_line(l, line)).collect();
            if let Some(p) = path_of(&lines, look.k, look.at) {
                let c = part.rgba.map(|v| (f32::from(v) * 0.8) as u8);
                let pen = paint([c[0], c[1], c[2], 255], (1.0 - fill) * look.alpha, look.bgra);
                pm.stroke_path(&p, &pen, &stroke(px * 1.6), id, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_has_a_cat_in_colour() {
        let cat = picture('\u{1F431}').expect("Segoe UI Emoji's cat");
        assert!((cat.size.1 - 1.0).abs() < 1e-3 && (0.6..1.6).contains(&cat.size.0), "{:?}", cat.size);
        assert!(cat.parts.len() >= 4, "{} layers", cat.parts.len());
        let colours: std::collections::HashSet<_> = cat.parts.iter().map(|p| p.rgba).collect();
        assert!(colours.len() >= 3, "flat colours of its own");
        assert!(picture('A').is_none(), "a letter is no picture");
    }

    #[test]
    fn a_line_is_drawn_from_its_start() {
        let l = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)];
        assert_eq!(part_of_line(&l, 0.25), vec![(0.0, 0.0), (5.0, 0.0)]);
        assert_eq!(part_of_line(&l, 0.75), vec![(0.0, 0.0), (10.0, 0.0), (10.0, 5.0)]);
        assert_eq!(part_of_line(&l, 1.0), l.to_vec());
        assert_eq!(part_of_line(&l, 0.0), vec![(0.0, 0.0)]);
    }

    #[test]
    fn a_tint_changes_the_colour_and_leaves_the_eyes() {
        let part = |rgba| Part { lines: vec![vec![(0.0, 0.0), (1.0, 1.0)]], rgba, pen: None };
        let s = Sketch { parts: vec![part([250, 170, 40, 255]), part([10, 10, 10, 255])], size: (1.0, 1.0) };
        let blue = s.tinted((40, 90, 230));
        let c = blue.parts[0].rgba;
        assert!(c[2] > c[0] && c[2] > c[1], "{c:?}");
        assert_eq!(blue.parts[1].rgba, [10, 10, 10, 255]);
    }
}
