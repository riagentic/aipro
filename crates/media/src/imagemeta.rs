//! What an image is, read from its own first bytes.
//!
//! An imported file is identified before anything touches it: the format decides the extension it is
//! filed under, the dimensions drive the plan, and a file that is not an image at all is refused at the
//! door rather than handed to a decoder. Pure, allocation-free.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageFormat {
    Png,
    Jpeg,
    Webp,
    Gif,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageMeta {
    pub format: ImageFormat,
    pub width: u32,
    pub height: u32,
}

/// Longest signature we ever need to see (RIFF….WEBPVP8?).
pub const SNIFF_BYTES: usize = 32;

fn u16be(b: &[u8], i: usize) -> u32 {
    u32::from(u16::from_be_bytes([b[i], b[i + 1]]))
}
fn u16le(b: &[u8], i: usize) -> u32 {
    u32::from(u16::from_le_bytes([b[i], b[i + 1]]))
}
fn u32be(b: &[u8], i: usize) -> u32 {
    u32::from_be_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}
fn u32le(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

fn starts(b: &[u8], sig: &[u8], at: usize) -> bool {
    b.get(at..at + sig.len()) == Some(sig)
}

fn meta(format: ImageFormat, width: u32, height: u32) -> Option<ImageMeta> {
    Some(ImageMeta { format, width, height })
}

fn png(b: &[u8]) -> Option<ImageMeta> {
    // IHDR is always the first chunk: length(4) type(4) width(4) height(4).
    if !starts(b, b"\x89PNG\r\n\x1a\n", 0) || b.len() < 24 || !starts(b, b"IHDR", 12) {
        return None;
    }
    meta(ImageFormat::Png, u32be(b, 16), u32be(b, 20))
}

fn gif(b: &[u8]) -> Option<ImageMeta> {
    if !starts(b, b"GIF8", 0) || b.len() < 10 {
        return None;
    }
    meta(ImageFormat::Gif, u16le(b, 6), u16le(b, 8))
}

fn webp(b: &[u8]) -> Option<ImageMeta> {
    if !starts(b, b"RIFF", 0) || !starts(b, b"WEBP", 8) {
        return None;
    }
    match b.get(12..16)? {
        // Lossy: a 3-byte frame tag, the 3-byte start code, then 14-bit dims.
        b"VP8 " if b.len() >= 30 => meta(ImageFormat::Webp, u16le(b, 26) & 0x3fff, u16le(b, 28) & 0x3fff),
        // Lossless: 14 bits each, packed little-endian after the 0x2f signature.
        b"VP8L" if b.len() >= 25 => {
            let bits = u32le(b, 21);
            meta(ImageFormat::Webp, (bits & 0x3fff) + 1, ((bits >> 14) & 0x3fff) + 1)
        }
        // Extended: 24-bit minus-one canvas size.
        b"VP8X" if b.len() >= 30 => {
            let u24 = |i: usize| u32::from(b[i]) | u32::from(b[i + 1]) << 8 | u32::from(b[i + 2]) << 16;
            meta(ImageFormat::Webp, u24(24) + 1, u24(27) + 1)
        }
        _ => None,
    }
}

/// JPEG needs a walk: dimensions live in whichever SOF marker appears, after an arbitrary run of metadata
/// segments. Bounded by the buffer, so a malformed file ends the scan instead of looping.
fn jpeg(b: &[u8]) -> Option<ImageMeta> {
    if !starts(b, b"\xff\xd8", 0) {
        return None;
    }
    let mut i = 2;
    while i + 9 < b.len() {
        if b[i] != 0xff {
            i += 1;
            continue;
        }
        let marker = b[i + 1];
        if marker == 0xd8 || marker == 0x01 || (0xd0..=0xd7).contains(&marker) {
            i += 2;
            continue;
        }
        let length = u16be(b, i + 2) as usize;
        if length < 2 {
            return None;
        }
        // SOF0..SOF15, excluding the DHT/JPG/DAC markers interleaved with them.
        if (0xc0..=0xcf).contains(&marker) && ![0xc4, 0xc8, 0xcc].contains(&marker) {
            return meta(ImageFormat::Jpeg, u16be(b, i + 7), u16be(b, i + 5));
        }
        if marker == 0xda {
            return None; // scan data — dimensions were never given
        }
        i += 2 + length;
    }
    None
}

/// `None` for anything this app will not accept as a starting frame (16–16384 px a side).
pub fn image_meta(bytes: &[u8]) -> Option<ImageMeta> {
    let m = png(bytes).or_else(|| jpeg(bytes)).or_else(|| webp(bytes)).or_else(|| gif(bytes))?;
    let ok = |v: u32| (16..=16384).contains(&v);
    (ok(m.width) && ok(m.height)).then_some(m)
}

pub fn extension_for(format: ImageFormat) -> &'static str {
    match format {
        ImageFormat::Png => "png",
        ImageFormat::Jpeg => "jpg",
        ImageFormat::Webp => "webp",
        ImageFormat::Gif => "gif",
    }
}
