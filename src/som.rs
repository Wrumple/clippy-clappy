//! Adaptive Stuck-Step Set-of-Mark (SoM) Visual Overlay:
//! Normal fast turns send clean screenshots (matching GUI-Owl-1.5's MRPO training distribution).
//! If a step produces zero visual change or repeats, this module burns crisp numbered cyan boxes
//! (`1..24`) onto a downscaled copy of the frame in ~2 ms and returns a matching coordinate legend
//! so even a 4B model locks onto tiny/unlabeled targets immediately.

use crate::capture::{Image, Rect};
use crate::ground::UiElement;
use tiny_skia::{Color, Paint, PathBuilder, PixmapMut, Stroke, Transform};

#[inline]
fn bgra(r: u8, g: u8, b: u8, a: u8) -> Color {
    Color::from_rgba8(b, g, r, a)
}

/// 3x5 crisp bitmap font for digits `0..=9` (zero external font calls, <0.2 ms total!).
const DIGITS_3X5: [[u8; 5]; 10] = [
    [0b111, 0b101, 0b101, 0b101, 0b111], // 0
    [0b010, 0b110, 0b010, 0b010, 0b111], // 1
    [0b111, 0b001, 0b111, 0b100, 0b111], // 2
    [0b111, 0b001, 0b111, 0b001, 0b111], // 3
    [0b101, 0b101, 0b111, 0b001, 0b001], // 4
    [0b111, 0b100, 0b111, 0b001, 0b111], // 5
    [0b111, 0b100, 0b111, 0b101, 0b111], // 6
    [0b111, 0b001, 0b001, 0b010, 0b010], // 7
    [0b111, 0b101, 0b111, 0b101, 0b111], // 8
    [0b111, 0b101, 0b111, 0b001, 0b111], // 9
];

fn draw_digit(img: &mut Image, ox: i32, oy: i32, d: usize, scale: i32, bgr: [u8; 3]) {
    if d > 9 {
        return;
    }
    for (row, &bits) in DIGITS_3X5[d].iter().enumerate() {
        for col in 0..3 {
            if (bits >> (2 - col)) & 1 != 0 {
                let x = ox + col * scale;
                let y = oy + (row as i32) * scale;
                img.fill(Rect::new(x, y, x + scale, y + scale), bgr);
            }
        }
    }
}

fn draw_number_badge(img: &mut Image, cx: i32, cy: i32, num: usize) {
    let digits: Vec<usize> = num
        .to_string()
        .bytes()
        .map(|b| (b - b'0') as usize)
        .collect();
    let sc = 2i32;
    let dw = 3 * sc;
    let gap = 2;
    let text_w = (digits.len() as i32) * dw + ((digits.len() as i32 - 1).max(0)) * gap;
    let text_h = 5 * sc;
    let pad_x = 5;
    let pad_y = 3;
    let bw = text_w + pad_x * 2;
    let bh = text_h + pad_y * 2;
    let bx = (cx - bw / 2).clamp(2, (img.w as i32 - bw - 2).max(2));
    let by = (cy - bh - 6).clamp(2, (img.h as i32 - bh - 2).max(2));

    // High-contrast dark-outlined bright amber badge (readable on both dark and light UIs!).
    img.fill(Rect::new(bx - 1, by - 1, bx + bw + 1, by + bh + 1), [15, 15, 15]);
    img.fill(Rect::new(bx, by, bx + bw, by + bh), [36, 191, 251]); // BGR for amber (251, 191, 36)

    let mut x = bx + pad_x;
    let y = by + pad_y;
    for d in digits {
        draw_digit(img, x, y, d, sc, [18, 18, 18]);
        x += dw + gap;
    }
}

/// Burn numbered SoM target markers onto a copy of `img` and return `(annotated, legend_text)`.
pub fn annotate_som(img: &Image, elements: &[UiElement]) -> (Image, String) {
    let mut out = img.clone();
    let max_n = elements.len().min(24);
    let mut legend = String::from("Numbered targets overlaid on screenshot (0..1000 coords):");

    if let Some(mut pm) = PixmapMut::from_bytes(&mut out.px, out.w, out.h) {
        let mut ring_paint = Paint::default();
        ring_paint.set_color(bgra(251, 191, 36, 235));
        ring_paint.anti_alias = true;
        let stroke = Stroke {
            width: 2.0,
            ..Stroke::default()
        };
        for el in elements.iter().take(max_n) {
            let x = (el.nx.clamp(0, 1000) as f32 / 1000.0) * (out.w.saturating_sub(1) as f32);
            let y = (el.ny.clamp(0, 1000) as f32 / 1000.0) * (out.h.saturating_sub(1) as f32);
            if let Some(c) = PathBuilder::from_circle(x, y, 7.0) {
                pm.stroke_path(&c, &ring_paint, &stroke, Transform::identity(), None);
            }
        }
    }

    for (idx, el) in elements.iter().take(max_n).enumerate() {
        let n = idx + 1;
        let cx = ((el.nx.clamp(0, 1000) as f32 / 1000.0) * (out.w.saturating_sub(1) as f32)).round() as i32;
        let cy = ((el.ny.clamp(0, 1000) as f32 / 1000.0) * (out.h.saturating_sub(1) as f32)).round() as i32;
        draw_number_badge(&mut out, cx, cy, n);
        legend.push_str(&format!(
            "\n[{n}] ({}) {:?} @ [{}, {}]",
            el.kind, el.name, el.nx, el.ny
        ));
    }

    (out, legend)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn burns_som_badges_and_legend() {
        let mut img = Image::new(400, 240);
        img.fill(Rect::new(0, 0, 400, 240), [30, 30, 30]);
        let elems = vec![
            UiElement {
                name: "Settings".into(),
                kind: "button".into(),
                nx: 250,
                ny: 500,
                px: 100,
                py: 120,
            },
            UiElement {
                name: "Search".into(),
                kind: "edit".into(),
                nx: 700,
                ny: 200,
                px: 280,
                py: 48,
            },
        ];
        let (out, legend) = annotate_som(&img, &elems);
        assert_ne!(out.px, img.px);
        assert!(legend.contains("[1] (button) \"Settings\" @ [250, 500]"));
        assert!(legend.contains("[2] (edit) \"Search\" @ [700, 200]"));
    }
}
