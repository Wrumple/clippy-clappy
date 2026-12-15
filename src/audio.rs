//! Standalone full-duplex WASAPI voice I/O:
//! - 16 kHz mono s16le microphone capture in 40 ms blocks (with live RMS level meter)
//! - Native-mix (`GetMixFormat()`) WASAPI speaker with 24 kHz -> native rate linear resampling,
//!   auto-fallback across render endpoints, and instant barge-in flush.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows::Win32::Media::Audio::{
    AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM,
    AUDCLNT_STREAMFLAGS_EVENTCALLBACK, AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
    DEVICE_STATE_ACTIVE, IAudioCaptureClient, IAudioClient, IAudioRenderClient, IMMDevice,
    IMMDeviceEnumerator, MMDeviceEnumerator, WAVEFORMATEX, WAVEFORMATEXTENSIBLE, eCapture,
    eConsole, eMultimedia, eRender,
};
use windows::Win32::System::Com::{
    CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

pub const MIC_RATE: u32 = 16_000;
pub const MIC_BLOCK_SAMPLES: usize = 640; // 40 ms
pub const SPEAKER_RATE: u32 = 24_000;

pub fn f32_to_s16le(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn s16le_to_f32(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        out.push(f32::from(i16::from_le_bytes(*pair)) / 32768.0);
    }
    out
}

pub fn resample_mono(src: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if src.is_empty() || src_rate == 0 || dst_rate == 0 {
        return Vec::new();
    }
    if src_rate == dst_rate {
        return src.to_vec();
    }
    let out_len = ((src.len() as u64 * u64::from(dst_rate)) / u64::from(src_rate)).max(1) as usize;
    let ratio = f64::from(src_rate) / f64::from(dst_rate);
    let last = src.len() - 1;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = (pos as usize).min(last);
        let next = (idx + 1).min(last);
        let frac = (pos - idx as f64) as f32;
        out.push(src[idx] * (1.0 - frac) + src[next] * frac);
    }
    out
}

pub fn rms_level(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f32 = samples.iter().map(|&s| s * s).sum();
    (sum / samples.len() as f32).sqrt().min(1.0)
}

pub struct LiveMic {
    rx: mpsc::Receiver<Vec<u8>>,
    muted: Arc<AtomicBool>,
    level_bits: Arc<AtomicU32>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl LiveMic {
    pub fn open() -> Result<Self, String> {
        let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(32);
        let muted = Arc::new(AtomicBool::new(false));
        let level_bits = Arc::new(AtomicU32::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();

        let (m2, l2, s2) = (muted.clone(), level_bits.clone(), stop.clone());
        let thread = std::thread::Builder::new()
            .name("clappy-mic".into())
            .spawn(move || mic_loop(tx, m2, l2, s2, ready_tx))
            .map_err(|e| format!("mic thread: {e}"))?;
        ready_rx
            .recv()
            .map_err(|_| "mic thread exited before ready".to_string())??;

        Ok(Self {
            rx,
            muted,
            level_bits,
            stop,
            thread: Some(thread),
        })
    }

    pub fn set_muted(&self, m: bool) {
        self.muted.store(m, Ordering::Release);
    }

    pub fn level(&self) -> f32 {
        f32::from_bits(self.level_bits.load(Ordering::Relaxed))
    }

    pub fn recv_timeout(&self, timeout: Duration) -> Result<Vec<u8>, mpsc::RecvTimeoutError> {
        self.rx.recv_timeout(timeout)
    }
}

impl Drop for LiveMic {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn mic_loop(
    tx: mpsc::SyncSender<Vec<u8>>,
    muted: Arc<AtomicBool>,
    level_bits: Arc<AtomicU32>,
    stop: Arc<AtomicBool>,
    ready: mpsc::Sender<Result<(), String>>,
) {
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let err = |w: &str, e: &windows::core::Error| format!("{w}: 0x{:08X}", e.code().0 as u32);
        let opened: Result<_, String> = (|| {
            let en: IMMDeviceEnumerator =
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL).map_err(|e| err("Audio", &e))?;
            let dev = en
                .GetDefaultAudioEndpoint(eCapture, eConsole)
                .map_err(|e| err("Default mic", &e))?;
            let client = dev
                .Activate::<IAudioClient>(CLSCTX_ALL, None)
                .map_err(|e| err("Open mic", &e))?;
            let fmt = WAVEFORMATEX {
                wFormatTag: 3, // IEEE float
                nChannels: 1,
                nSamplesPerSec: MIC_RATE,
                nAvgBytesPerSec: MIC_RATE * 4,
                nBlockAlign: 4,
                wBitsPerSample: 32,
                cbSize: 0,
            };
            let flags = AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
                | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY
                | AUDCLNT_STREAMFLAGS_EVENTCALLBACK;
            client
                .Initialize(AUDCLNT_SHAREMODE_SHARED, flags, 500_000, 0, &fmt, None)
                .map_err(|e| err("Mic init", &e))?;
            let ev = CreateEventW(None, false, false, None).map_err(|e| err("Mic event", &e))?;
            client.SetEventHandle(ev).map_err(|e| err("Mic event handle", &e))?;
            let cap = client
                .GetService::<IAudioCaptureClient>()
                .map_err(|e| err("Mic capture", &e))?;
            client.Start().map_err(|e| err("Mic start", &e))?;
            Ok((client, cap, ev))
        })();

        let (client, cap, ev) = match opened {
            Ok(v) => {
                let _ = ready.send(Ok(()));
                v
            }
            Err(e) => {
                let _ = ready.send(Err(e));
                return;
            }
        };

        let mut pending: Vec<f32> = Vec::with_capacity(MIC_BLOCK_SAMPLES * 2);
        while !stop.load(Ordering::Acquire) {
            if WaitForSingleObject(ev, 50) == WAIT_OBJECT_0 {
                while let Ok(pkt) = cap.GetNextPacketSize() {
                    if pkt == 0 {
                        break;
                    }
                    let mut ptr = std::ptr::null_mut();
                    let mut frames = 0u32;
                    let mut flags = 0u32;
                    if cap.GetBuffer(&mut ptr, &mut frames, &mut flags, None, None).is_err() {
                        break;
                    }
                    let n = frames as usize;
                    if (flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32) != 0 || ptr.is_null() {
                        pending.resize(pending.len() + n, 0.0);
                    } else {
                        let slice = std::slice::from_raw_parts(ptr as *const f32, n);
                        pending.extend_from_slice(slice);
                    }
                    let _ = cap.ReleaseBuffer(frames);
                }
                while pending.len() >= MIC_BLOCK_SAMPLES {
                    let block: Vec<f32> = pending.drain(..MIC_BLOCK_SAMPLES).collect();
                    if muted.load(Ordering::Acquire) {
                        level_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
                    } else {
                        level_bits.store(rms_level(&block).to_bits(), Ordering::Relaxed);
                        let _ = tx.try_send(f32_to_s16le(&block));
                    }
                }
            }
        }
        let _ = client.Stop();
        let _ = CloseHandle(ev);
    }
}

#[derive(Clone, Copy)]
enum MixSample {
    Float32,
    Int16,
}

#[derive(Clone, Copy)]
struct MixSpec {
    rate: u32,
    channels: usize,
    sample: MixSample,
}

pub struct LiveSpeaker {
    input_rate: u32,
    mix_rate: u32,
    queue: Arc<Mutex<VecDeque<f32>>>,
    flush_req: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl LiveSpeaker {
    pub fn open(input_rate: u32) -> Result<Self, String> {
        let queue = Arc::new(Mutex::new(VecDeque::with_capacity(48_000 * 4)));
        let flush_req = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let (ready_tx, ready_rx) = mpsc::channel::<Result<u32, String>>();

        let (q2, f2, s2) = (queue.clone(), flush_req.clone(), stop.clone());
        let thread = std::thread::Builder::new()
            .name("clappy-speaker".into())
            .spawn(move || speaker_loop(q2, f2, s2, ready_tx))
            .map_err(|e| format!("speaker thread: {e}"))?;
        let mix_rate = ready_rx
            .recv()
            .map_err(|_| "speaker thread exited before ready".to_string())??;
        Ok(Self {
            input_rate,
            mix_rate,
            queue,
            flush_req,
            stop,
            thread: Some(thread),
        })
    }

    pub fn mix_rate(&self) -> u32 {
        self.mix_rate
    }

    pub fn push_s16le(&self, pcm_bytes: &[u8]) {
        if pcm_bytes.len() < 2 {
            return;
        }
        let mono = s16le_to_f32(pcm_bytes);
        let resampled = resample_mono(&mono, self.input_rate, self.mix_rate);
        if let Ok(mut q) = self.queue.lock() {
            let max_samples = self.mix_rate as usize * 15;
            if q.len() + resampled.len() > max_samples {
                let drop_n = (q.len() + resampled.len())
                    .saturating_sub(max_samples)
                    .min(q.len());
                q.drain(..drop_n);
            }
            q.extend(resampled);
        }
    }

    pub fn flush(&self) {
        if let Ok(mut q) = self.queue.lock() {
            q.clear();
        }
        self.flush_req.store(true, Ordering::Release);
    }
}

impl Drop for LiveSpeaker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn parse_mix_spec(ptr: *const WAVEFORMATEX) -> Result<MixSpec, String> {
    if ptr.is_null() {
        return Err("null mix format".into());
    }
    let wf = unsafe { *ptr };
    let channels = usize::from(wf.nChannels).max(1);
    let rate = wf.nSamplesPerSec;
    let bits = wf.wBitsPerSample;
    let sample = match wf.wFormatTag {
        3 if bits == 32 => MixSample::Float32,
        1 if bits == 16 => MixSample::Int16,
        0xFFFE => {
            let ext = unsafe { *(ptr as *const WAVEFORMATEXTENSIBLE) };
            match (ext.SubFormat.data1, bits) {
                (3, 32) => MixSample::Float32,
                (1, 16) => MixSample::Int16,
                (s, b) => return Err(format!("unsupported extensible format sub={s} bits={b}")),
            }
        }
        tag => return Err(format!("unsupported format tag={tag} bits={bits}")),
    };
    Ok(MixSpec { rate, channels, sample })
}

fn try_open_render(dev: &IMMDevice) -> Result<(IAudioClient, IAudioRenderClient, u32, MixSpec), String> {
    let err = |w: &str, e: &windows::core::Error| format!("{w}: 0x{:08X}", e.code().0 as u32);
    unsafe {
        let client = dev.Activate::<IAudioClient>(CLSCTX_ALL, None).map_err(|e| err("Activate", &e))?;
        let mix_ptr = client.GetMixFormat().map_err(|e| err("GetMixFormat", &e))?;
        let spec = parse_mix_spec(mix_ptr);
        let init_res = if spec.is_ok() {
            client
                .Initialize(AUDCLNT_SHAREMODE_SHARED, 0, 2_000_000, 0, mix_ptr, None)
                .or_else(|_| client.Initialize(AUDCLNT_SHAREMODE_SHARED, 0, 0, 0, mix_ptr, None))
                .map_err(|e| err("Initialize", &e))
        } else {
            Ok(())
        };
        CoTaskMemFree(Some(mix_ptr.cast()));
        let spec = spec?;
        init_res?;
        let buf = client.GetBufferSize().map_err(|e| err("BufferSize", &e))?;
        let render = client.GetService::<IAudioRenderClient>().map_err(|e| err("Render", &e))?;
        Ok((client, render, buf, spec))
    }
}

fn open_any_speaker() -> Result<(IAudioClient, IAudioRenderClient, u32, MixSpec), String> {
    let err = |w: &str, e: &windows::core::Error| format!("{w}: 0x{:08X}", e.code().0 as u32);
    unsafe {
        let en: IMMDeviceEnumerator =
            CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL).map_err(|e| err("Audio", &e))?;
        let mut last = String::from("no active speaker");
        for role in [eConsole, eMultimedia] {
            if let Ok(dev) = en.GetDefaultAudioEndpoint(eRender, role) {
                match try_open_render(&dev) {
                    Ok(v) => return Ok(v),
                    Err(e) => last = e,
                }
            }
        }
        if let Ok(list) = en.EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE)
            && let Ok(n) = list.GetCount()
        {
            for i in 0..n {
                if let Ok(dev) = list.Item(i) {
                    match try_open_render(&dev) {
                        Ok(v) => return Ok(v),
                        Err(e) => last = format!("endpoint#{i} {e}"),
                    }
                }
            }
        }
        Err(last)
    }
}

fn speaker_loop(
    queue: Arc<Mutex<VecDeque<f32>>>,
    flush_req: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    ready: mpsc::Sender<Result<u32, String>>,
) {
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
    }
    let (client, render, buf_frames, spec) = match open_any_speaker() {
        Ok(v) => {
            let _ = ready.send(Ok(v.3.rate));
            v
        }
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    let mut started = false;
    while !stop.load(Ordering::Acquire) {
        if flush_req.swap(false, Ordering::AcqRel) {
            if started {
                unsafe {
                    let _ = client.Stop();
                    let _ = client.Reset();
                }
                started = false;
            }
            std::thread::sleep(Duration::from_millis(6));
            continue;
        }
        let padding = unsafe { client.GetCurrentPadding().unwrap_or(0) };
        let room = buf_frames.saturating_sub(padding) as usize;
        let chunk: Vec<f32> = if room > 0 {
            queue
                .lock()
                .ok()
                .map(|mut q| {
                    let n = room.min(q.len());
                    q.drain(..n).collect()
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        if !chunk.is_empty() {
            unsafe {
                if let Ok(ptr) = render.GetBuffer(chunk.len() as u32) {
                    match spec.sample {
                        MixSample::Float32 => {
                            let dst = std::slice::from_raw_parts_mut(
                                ptr as *mut f32,
                                chunk.len() * spec.channels,
                            );
                            for (i, &s) in chunk.iter().enumerate() {
                                let base = i * spec.channels;
                                for ch in 0..spec.channels {
                                    dst[base + ch] = s;
                                }
                            }
                        }
                        MixSample::Int16 => {
                            let dst = std::slice::from_raw_parts_mut(
                                ptr as *mut i16,
                                chunk.len() * spec.channels,
                            );
                            for (i, &s) in chunk.iter().enumerate() {
                                let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                                let base = i * spec.channels;
                                for ch in 0..spec.channels {
                                    dst[base + ch] = v;
                                }
                            }
                        }
                    }
                    let _ = render.ReleaseBuffer(chunk.len() as u32, 0);
                }
                if !started {
                    let _ = client.Start();
                    started = true;
                }
            }
        } else if started && padding == 0 {
            unsafe {
                let _ = client.Stop();
                let _ = client.Reset();
            }
            started = false;
        }
        std::thread::sleep(Duration::from_millis(8));
    }
    if started {
        unsafe {
            let _ = client.Stop();
            let _ = client.Reset();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_resample_and_pcm_work() {
        let s = [0.0f32, 0.5, 1.0, -0.5];
        let b = f32_to_s16le(&s);
        let back = s16le_to_f32(&b);
        assert_eq!(back.len(), 4);
        assert!((back[1] - 0.5).abs() < 0.001);
        assert_eq!(resample_mono(&s, 24_000, 48_000).len(), 8);
    }
}
