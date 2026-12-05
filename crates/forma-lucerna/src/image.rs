//! Zero-dependency PNG and baseline-JPEG decoders for material texture maps.
//!
//! Scope is what PBR texture sets actually use:
//! - PNG: grey / grey+alpha / RGB / RGBA / palette, 1–16 bit, non-interlaced.
//! - JPEG: baseline and extended-sequential Huffman (SOF0/SOF1), 1 or 3 components, any
//!   sampling factors, restart intervals. Progressive and arithmetic-coded JPEGs are rejected
//!   with a clear message (re-save them as baseline).
//!
//! Output is 8 bits per channel, top row first.

/// Decoded 8-bit image, `channels` of 1 (grey), 3 (RGB) or 4 (RGBA), top row first.
#[derive(Debug, Clone)]
pub struct Image8 {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub data: Vec<u8>,
}

/// Decode PNG or JPEG bytes (detected by signature).
pub fn decode(bytes: &[u8]) -> Result<Image8, String> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        decode_png(bytes)
    } else if bytes.starts_with(&[0xFF, 0xD8]) {
        decode_jpeg(bytes)
    } else {
        Err("unsupported image format (expected PNG or JPEG)".into())
    }
}

// ============================================================================ inflate (RFC 1951)

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    bit: u32,
    nbits: u32,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, bit: 0, nbits: 0 }
    }

    #[inline]
    fn need(&mut self, n: u32) -> Result<(), String> {
        while self.nbits < n {
            let b = *self.data.get(self.pos).ok_or("truncated deflate stream")?;
            self.pos += 1;
            self.bit |= (b as u32) << self.nbits;
            self.nbits += 8;
        }
        Ok(())
    }

    #[inline]
    fn bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.need(n)?;
        let v = self.bit & ((1u32 << n) - 1);
        self.bit >>= n;
        self.nbits -= n;
        Ok(v)
    }

    fn align(&mut self) {
        self.bit = 0;
        self.nbits = 0;
    }
}

/// Canonical Huffman table with a 9-bit fast lookup plus a slow path.
struct Huff {
    counts: [u16; 16],
    symbols: Vec<u16>,
    /// `fast[code_reversed_9bits] = (symbol << 4) | len`, `0` = slow path.
    fast: Vec<u16>,
}

const FAST_BITS: u32 = 9;

impl Huff {
    fn new(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            counts[l as usize] += 1;
        }
        counts[0] = 0;
        let mut offs = [0u16; 16];
        for i in 1..16 {
            offs[i] = offs[i - 1] + counts[i - 1];
        }
        let mut symbols = vec![0u16; lengths.len()];
        for (s, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbols[offs[l as usize] as usize] = s as u16;
                offs[l as usize] += 1;
            }
        }
        // Fast table: enumerate canonical codes.
        let mut fast = vec![0u16; 1 << FAST_BITS];
        let mut code = 0u32;
        let mut idx = 0usize;
        for len in 1..16u32 {
            for _ in 0..counts[len as usize] {
                if len <= FAST_BITS {
                    let sym = symbols[idx];
                    // Reverse `len` bits of `code` (deflate codes are read LSB-first).
                    let mut rev = 0u32;
                    for b in 0..len {
                        rev |= ((code >> b) & 1) << (len - 1 - b);
                    }
                    let step = 1u32 << len;
                    let mut r = rev;
                    while r < (1 << FAST_BITS) {
                        fast[r as usize] = (sym << 4) | len as u16;
                        r += step;
                    }
                }
                code += 1;
                idx += 1;
            }
            code <<= 1;
        }
        Ok(Self { counts, symbols, fast })
    }

    fn decode(&self, br: &mut Bits) -> Result<u16, String> {
        // Fast path when enough bits are buffered (or obtainable).
        if br.nbits < FAST_BITS {
            let _ = br.need(FAST_BITS);
        }
        if br.nbits >= FAST_BITS {
            let e = self.fast[(br.bit & ((1 << FAST_BITS) - 1)) as usize];
            if e != 0 {
                let len = (e & 15) as u32;
                br.bit >>= len;
                br.nbits -= len;
                return Ok(e >> 4);
            }
        }
        // Slow canonical decode, bit by bit.
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= br.bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err("invalid Huffman code in deflate stream".into())
    }
}

const LEN_BASE: [u16; 29] =
    [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
    8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] =
    [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

/// Inflate a raw deflate stream, appending to `out`.
pub fn inflate(data: &[u8], out: &mut Vec<u8>) -> Result<(), String> {
    let mut br = Bits::new(data);
    loop {
        let last = br.bits(1)?;
        match br.bits(2)? {
            0 => {
                br.align();
                let p = br.pos;
                if p + 4 > data.len() {
                    return Err("truncated stored block".into());
                }
                let len = u16::from_le_bytes([data[p], data[p + 1]]) as usize;
                let s = p + 4;
                let chunk = data.get(s..s + len).ok_or("truncated stored block")?;
                out.extend_from_slice(chunk);
                br.pos = s + len;
            }
            1 => {
                let mut l = [0u8; 288];
                l[..144].fill(8);
                l[144..256].fill(9);
                l[256..280].fill(7);
                l[280..].fill(8);
                let lit = Huff::new(&l)?;
                let dist = Huff::new(&[5u8; 30])?;
                inflate_block(&mut br, out, &lit, &dist)?;
            }
            2 => {
                let hlit = br.bits(5)? as usize + 257;
                let hdist = br.bits(5)? as usize + 1;
                let hclen = br.bits(4)? as usize + 4;
                const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                let mut cl = [0u8; 19];
                for &o in ORDER.iter().take(hclen) {
                    cl[o] = br.bits(3)? as u8;
                }
                let clh = Huff::new(&cl)?;
                let mut lens = vec![0u8; hlit + hdist];
                let mut i = 0;
                while i < hlit + hdist {
                    let sym = clh.decode(&mut br)?;
                    match sym {
                        0..=15 => {
                            lens[i] = sym as u8;
                            i += 1;
                        }
                        16 => {
                            let prev = *lens.get(i.wrapping_sub(1)).ok_or("repeat with no previous length")?;
                            let n = 3 + br.bits(2)? as usize;
                            for _ in 0..n {
                                *lens.get_mut(i).ok_or("code lengths overflow")? = prev;
                                i += 1;
                            }
                        }
                        17 | 18 => {
                            let n = if sym == 17 { 3 + br.bits(3)? as usize } else { 11 + br.bits(7)? as usize };
                            i += n;
                            if i > hlit + hdist {
                                return Err("code lengths overflow".into());
                            }
                        }
                        _ => return Err("bad code-length symbol".into()),
                    }
                }
                let lit = Huff::new(&lens[..hlit])?;
                let dist = Huff::new(&lens[hlit..])?;
                inflate_block(&mut br, out, &lit, &dist)?;
            }
            _ => return Err("invalid deflate block type".into()),
        }
        if last == 1 {
            return Ok(());
        }
    }
}

fn inflate_block(br: &mut Bits, out: &mut Vec<u8>, lit: &Huff, dist: &Huff) -> Result<(), String> {
    loop {
        let sym = lit.decode(br)? as usize;
        if sym < 256 {
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let li = sym - 257;
            if li >= 29 {
                return Err("bad length symbol".into());
            }
            let len = LEN_BASE[li] as usize + br.bits(LEN_EXTRA[li] as u32)? as usize;
            let di = dist.decode(br)? as usize;
            if di >= 30 {
                return Err("bad distance symbol".into());
            }
            let d = DIST_BASE[di] as usize + br.bits(DIST_EXTRA[di] as u32)? as usize;
            if d > out.len() {
                return Err("deflate distance before start of output".into());
            }
            let start = out.len() - d;
            if d >= len {
                out.extend_from_within(start..start + len);
            } else {
                for k in 0..len {
                    let b = out[start + k];
                    out.push(b);
                }
            }
        }
    }
}

// ============================================================================ PNG

fn decode_png(bytes: &[u8]) -> Result<Image8, String> {
    let mut p = 8;
    let (mut w, mut h, mut depth, mut ctype, mut interlace) = (0usize, 0usize, 0u8, 0u8, 0u8);
    let mut idat = Vec::new();
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut trns: Vec<u8> = Vec::new();
    while p + 8 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]]) as usize;
        let tag = &bytes[p + 4..p + 8];
        let body = bytes.get(p + 8..p + 8 + len).ok_or("truncated PNG chunk")?;
        match tag {
            b"IHDR" => {
                if body.len() < 13 {
                    return Err("bad IHDR".into());
                }
                w = u32::from_be_bytes([body[0], body[1], body[2], body[3]]) as usize;
                h = u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as usize;
                depth = body[8];
                ctype = body[9];
                interlace = body[12];
            }
            b"PLTE" => palette = body.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
            b"tRNS" => trns = body.to_vec(),
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
        p += 12 + len;
    }
    if w == 0 || h == 0 || w > 32768 || h > 32768 {
        return Err("PNG has invalid dimensions".into());
    }
    if interlace != 0 {
        return Err("interlaced (Adam7) PNG is not supported; re-save without interlacing".into());
    }
    let samples = match ctype {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => return Err(format!("unsupported PNG colour type {ctype}")),
    };
    if !matches!(depth, 1 | 2 | 4 | 8 | 16) || (depth < 8 && !matches!(ctype, 0 | 3)) {
        return Err(format!("unsupported PNG bit depth {depth}"));
    }
    if idat.len() < 2 {
        return Err("PNG has no image data".into());
    }
    let mut raw = Vec::with_capacity(h * (1 + w * samples * depth as usize / 8));
    inflate(&idat[2..], &mut raw)?; // skip the 2-byte zlib header
    let bits_pp = samples * depth as usize;
    let stride = (w * bits_pp).div_ceil(8);
    let bpp = bits_pp.div_ceil(8).max(1);
    if raw.len() < h * (stride + 1) {
        return Err("PNG image data is truncated".into());
    }
    // Unfilter in place into `img` (stride bytes per row).
    let mut img = vec![0u8; h * stride];
    for y in 0..h {
        let ft = raw[y * (stride + 1)];
        let src = &raw[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
        let (prev_rows, cur_rows) = img.split_at_mut(y * stride);
        let prev = if y > 0 { &prev_rows[(y - 1) * stride..] } else { &[][..] };
        let cur = &mut cur_rows[..stride];
        for x in 0..stride {
            let a = if x >= bpp { cur[x - bpp] as i32 } else { 0 };
            let b = if y > 0 { prev[x] as i32 } else { 0 };
            let c = if y > 0 && x >= bpp { prev[x - bpp] as i32 } else { 0 };
            let pred = match ft {
                0 => 0,
                1 => a,
                2 => b,
                3 => (a + b) / 2,
                4 => {
                    let pp = a + b - c;
                    let (pa, pb, pc) = ((pp - a).abs(), (pp - b).abs(), (pp - c).abs());
                    if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        c
                    }
                }
                _ => return Err(format!("bad PNG filter type {ft}")),
            };
            cur[x] = (src[x] as i32 + pred) as u8;
        }
    }
    // Expand to 8-bit output.
    let sample = |row: &[u8], i: usize| -> u16 {
        match depth {
            16 => u16::from_be_bytes([row[2 * i], row[2 * i + 1]]),
            8 => row[i] as u16,
            d => {
                let d = d as usize;
                let bit = i * d;
                ((row[bit / 8] >> (8 - d - bit % 8)) & ((1 << d) - 1) as u8) as u16
            }
        }
    };
    let to8 = |v: u16| -> u8 {
        match depth {
            16 => (v >> 8) as u8,
            8 => v as u8,
            d => ((v as u32 * 255) / ((1u32 << d) - 1)) as u8,
        }
    };
    let (channels, mut data) = match ctype {
        3 => {
            let alpha = !trns.is_empty();
            (if alpha { 4 } else { 3 }, Vec::with_capacity(w * h * 4))
        }
        0 => (1, Vec::with_capacity(w * h)),
        4 => (4, Vec::with_capacity(w * h * 4)),
        2 => (3, Vec::with_capacity(w * h * 3)),
        _ => (4, Vec::with_capacity(w * h * 4)),
    };
    for y in 0..h {
        let row = &img[y * stride..(y + 1) * stride];
        for x in 0..w {
            match ctype {
                3 => {
                    let i = sample(row, x) as usize;
                    let c = palette.get(i).copied().unwrap_or([0, 0, 0]);
                    data.extend_from_slice(&c);
                    if channels == 4 {
                        data.push(trns.get(i).copied().unwrap_or(255));
                    }
                }
                0 => data.push(to8(sample(row, x))),
                4 => {
                    let g = to8(sample(row, 2 * x));
                    data.extend_from_slice(&[g, g, g, to8(sample(row, 2 * x + 1))]);
                }
                _ => {
                    for c in 0..samples {
                        data.push(to8(sample(row, x * samples + c)));
                    }
                }
            }
        }
    }
    Ok(Image8 { width: w, height: h, channels, data })
}

// ============================================================================ JPEG (baseline)

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21,
    28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54,
    47, 55, 62, 63,
];

/// JPEG Huffman table: `(length, code) -> symbol` via per-length max codes + 9-bit lookup.
#[derive(Clone)]
struct JHuff {
    /// `lut[peek 9 bits] = (len << 8) | symbol`, 0 = slow path.
    lut: Vec<u16>,
    maxcode: [i32; 18],
    valptr: [i32; 17],
    mincode: [i32; 17],
    vals: Vec<u8>,
}

impl JHuff {
    fn new(counts: &[u8; 16], vals: &[u8]) -> Self {
        let mut maxcode = [-1i32; 18];
        let mut valptr = [0i32; 17];
        let mut mincode = [0i32; 17];
        let mut lut = vec![0u16; 1 << 9];
        let mut code = 0i32;
        let mut k = 0usize;
        for len in 1..=16usize {
            let n = counts[len - 1] as usize;
            valptr[len] = k as i32;
            mincode[len] = code;
            for _ in 0..n {
                if len <= 9 {
                    let shift = 9 - len;
                    let base = (code as usize) << shift;
                    for r in 0..(1usize << shift) {
                        if let Some(slot) = lut.get_mut(base + r) {
                            *slot = ((len as u16) << 8) | vals.get(k).copied().unwrap_or(0) as u16;
                        }
                    }
                }
                code += 1;
                k += 1;
            }
            maxcode[len] = if n > 0 { code - 1 } else { -1 };
            code <<= 1;
        }
        maxcode[17] = i32::MAX;
        Self { lut, maxcode, valptr, mincode, vals: vals.to_vec() }
    }
}

/// MSB-first bit reader over entropy-coded data with 0xFF00 unstuffing; stops at markers.
struct JBits<'a> {
    d: &'a [u8],
    pos: usize,
    acc: u64,
    n: u32,
    marker_hit: bool,
}

impl<'a> JBits<'a> {
    fn fill(&mut self) {
        while self.n <= 56 {
            let mut b = 0u8;
            if !self.marker_hit && self.pos < self.d.len() {
                b = self.d[self.pos];
                if b == 0xFF {
                    let nx = self.d.get(self.pos + 1).copied().unwrap_or(0);
                    if nx == 0x00 {
                        self.pos += 2;
                    } else {
                        self.marker_hit = true;
                        b = 0;
                    }
                } else {
                    self.pos += 1;
                }
            }
            self.acc |= (b as u64) << (56 - self.n);
            self.n += 8;
        }
    }

    #[inline]
    fn peek(&mut self, k: u32) -> u32 {
        if self.n < k {
            self.fill();
        }
        (self.acc >> (64 - k)) as u32
    }

    #[inline]
    fn skip(&mut self, k: u32) {
        self.acc <<= k;
        self.n -= k;
    }

    fn get(&mut self, k: u32) -> u32 {
        if k == 0 {
            return 0;
        }
        let v = self.peek(k);
        self.skip(k);
        v
    }

    fn decode(&mut self, h: &JHuff) -> Result<u8, String> {
        let e = h.lut[self.peek(9) as usize];
        if e != 0 {
            self.skip((e >> 8) as u32);
            return Ok((e & 0xff) as u8);
        }
        let mut code = 0i32;
        for len in 1..=16usize {
            code = (code << 1) | self.get(1) as i32;
            if code <= h.maxcode[len] {
                let i = h.valptr[len] + code - h.mincode[len];
                return h.vals.get(i as usize).copied().ok_or_else(|| "bad JPEG Huffman code".to_string());
            }
        }
        Err("bad JPEG Huffman code".into())
    }

    /// Value of a `k`-bit magnitude category (JPEG EXTEND).
    fn receive_extend(&mut self, k: u32) -> i32 {
        if k == 0 {
            return 0;
        }
        let v = self.get(k) as i32;
        if v < (1 << (k - 1)) {
            v - (1 << k) + 1
        } else {
            v
        }
    }

    /// Re-synchronise after a restart marker.
    fn restart(&mut self) {
        self.acc = 0;
        self.n = 0;
        // Find and skip the RSTn marker.
        while self.pos + 1 < self.d.len() {
            if self.d[self.pos] == 0xFF && (0xD0..=0xD7).contains(&self.d[self.pos + 1]) {
                self.pos += 2;
                break;
            }
            self.pos += 1;
        }
        self.marker_hit = false;
    }
}

struct Comp {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    td: usize,
    ta: usize,
    /// Component plane (`bw*8` × `bh*8` samples).
    plane: Vec<u8>,
    bw: usize,
    bh: usize,
    pred: i32,
}

fn idct_table() -> [[f32; 8]; 8] {
    let mut t = [[0f32; 8]; 8];
    for (x, row) in t.iter_mut().enumerate() {
        for (u, v) in row.iter_mut().enumerate() {
            let cu = if u == 0 { std::f32::consts::FRAC_1_SQRT_2 } else { 1.0 };
            *v = cu * (((2 * x + 1) as f32 * u as f32 * std::f32::consts::PI) / 16.0).cos() * 0.5;
        }
    }
    t
}

fn decode_jpeg(d: &[u8]) -> Result<Image8, String> {
    let mut qt = [[0u16; 64]; 4];
    let mut dc: Vec<Option<JHuff>> = vec![None; 4];
    let mut ac: Vec<Option<JHuff>> = vec![None; 4];
    let mut comps: Vec<Comp> = Vec::new();
    let (mut w, mut h) = (0usize, 0usize);
    let mut restart = 0usize;
    let mut adobe_transform: Option<u8> = None;
    let mut p = 2;
    let idct = idct_table();
    loop {
        // Find the next marker.
        while p < d.len() && d[p] != 0xFF {
            p += 1;
        }
        while p < d.len() && d[p] == 0xFF {
            p += 1;
        }
        let Some(&m) = d.get(p) else {
            return Err("JPEG ended before image data".into());
        };
        p += 1;
        if m == 0xD9 {
            return Err("JPEG has no scan".into());
        }
        if (0xD0..=0xD7).contains(&m) || m == 0x01 {
            continue;
        }
        let len =
            u16::from_be_bytes([*d.get(p).ok_or("truncated JPEG")?, *d.get(p + 1).ok_or("truncated JPEG")?]) as usize;
        let seg = d.get(p + 2..p + len).ok_or("truncated JPEG segment")?;
        match m {
            0xC0 | 0xC1 => {
                if seg[0] != 8 {
                    return Err("only 8-bit JPEG is supported".into());
                }
                h = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                w = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                let nc = seg[5] as usize;
                if nc != 1 && nc != 3 {
                    return Err(format!("JPEG with {nc} components is not supported (grey or YCbCr only)"));
                }
                for i in 0..nc {
                    let b = seg.get(6 + 3 * i..9 + 3 * i).ok_or("bad SOF")?;
                    comps.push(Comp {
                        id: b[0],
                        h: (b[1] >> 4).max(1) as usize,
                        v: (b[1] & 15).max(1) as usize,
                        tq: (b[2] & 3) as usize,
                        td: 0,
                        ta: 0,
                        plane: Vec::new(),
                        bw: 0,
                        bh: 0,
                        pred: 0,
                    });
                }
            }
            0xC2 | 0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                return Err(
                    "progressive/lossless/arithmetic JPEG is not supported; re-save as baseline JPEG or PNG".into()
                );
            }
            0xC4 => {
                let mut q = 0;
                while q + 17 <= seg.len() {
                    let tc = seg[q] >> 4;
                    let th = (seg[q] & 3) as usize;
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&seg[q + 1..q + 17]);
                    let n: usize = counts.iter().map(|&c| c as usize).sum();
                    let vals = seg.get(q + 17..q + 17 + n).ok_or("bad DHT")?;
                    let t = JHuff::new(&counts, vals);
                    if tc == 0 {
                        dc[th] = Some(t)
                    } else {
                        ac[th] = Some(t)
                    }
                    q += 17 + n;
                }
            }
            0xDB => {
                let mut q = 0;
                while q < seg.len() {
                    let pq = seg[q] >> 4;
                    let tq = (seg[q] & 3) as usize;
                    for k in 0..64 {
                        qt[tq][ZIGZAG[k]] = if pq == 0 {
                            *seg.get(q + 1 + k).ok_or("bad DQT")? as u16
                        } else {
                            u16::from_be_bytes([*seg.get(q + 1 + 2 * k).ok_or("bad DQT")?, seg[q + 2 + 2 * k]])
                        };
                    }
                    q += 1 + if pq == 0 { 64 } else { 128 };
                }
            }
            0xDD => restart = u16::from_be_bytes([seg[0], seg[1]]) as usize,
            0xEE => {
                if seg.len() >= 12 && &seg[..5] == b"Adobe" {
                    adobe_transform = Some(seg[11]);
                }
            }
            0xDA => {
                if comps.is_empty() {
                    return Err("JPEG scan before frame header".into());
                }
                let ns = seg[0] as usize;
                if ns != comps.len() {
                    return Err("multi-scan (non-interleaved) JPEG is not supported".into());
                }
                for i in 0..ns {
                    let cid = seg[1 + 2 * i];
                    let t = seg[2 + 2 * i];
                    let c = comps.iter_mut().find(|c| c.id == cid).ok_or("scan references unknown component")?;
                    c.td = (t >> 4) as usize & 3;
                    c.ta = (t & 15) as usize & 3;
                }
                let start = p + len;
                let hmax = comps.iter().map(|c| c.h).max().unwrap_or(1);
                let vmax = comps.iter().map(|c| c.v).max().unwrap_or(1);
                let mcux = w.div_ceil(8 * hmax);
                let mcuy = h.div_ceil(8 * vmax);
                for c in comps.iter_mut() {
                    c.bw = mcux * c.h;
                    c.bh = mcuy * c.v;
                    c.plane = vec![0u8; c.bw * 8 * c.bh * 8];
                }
                let mut br = JBits { d, pos: start, acc: 0, n: 0, marker_hit: false };
                let mut blk = [0f32; 64];
                let mut coef = [0i32; 64];
                let mut tmp = [0f32; 64];
                let total = mcux * mcuy;
                for mcu in 0..total {
                    if restart > 0 && mcu > 0 && mcu % restart == 0 {
                        br.restart();
                        for c in comps.iter_mut() {
                            c.pred = 0;
                        }
                    }
                    let (mx, my) = (mcu % mcux, mcu / mcux);
                    for c in comps.iter_mut() {
                        let dct = dc[c.td].as_ref().ok_or("missing DC Huffman table")?;
                        let act = ac[c.ta].as_ref().ok_or("missing AC Huffman table")?;
                        let q = &qt[c.tq];
                        for by in 0..c.v {
                            for bx in 0..c.h {
                                coef.fill(0);
                                let t = br.decode(dct)? as u32;
                                c.pred += br.receive_extend(t);
                                coef[0] = c.pred * q[0] as i32;
                                let mut k = 1;
                                while k < 64 {
                                    let rs = br.decode(act)?;
                                    let (r, s) = ((rs >> 4) as usize, (rs & 15) as u32);
                                    if s == 0 {
                                        if r == 15 {
                                            k += 16;
                                            continue;
                                        }
                                        break;
                                    }
                                    k += r;
                                    if k > 63 {
                                        break;
                                    }
                                    let z = ZIGZAG[k];
                                    coef[z] = br.receive_extend(s) * q[z] as i32;
                                    k += 1;
                                }
                                // Separable float IDCT.
                                for i in 0..64 {
                                    blk[i] = coef[i] as f32;
                                }
                                for y in 0..8 {
                                    for x in 0..8 {
                                        let mut s = 0.0;
                                        for u in 0..8 {
                                            s += idct[x][u] * blk[y * 8 + u];
                                        }
                                        tmp[y * 8 + x] = s;
                                    }
                                }
                                let gx = (mx * c.h + bx) * 8;
                                let gy = (my * c.v + by) * 8;
                                let pw = c.bw * 8;
                                for x in 0..8 {
                                    for y in 0..8 {
                                        let mut s = 0.0;
                                        for v in 0..8 {
                                            s += idct[y][v] * tmp[v * 8 + x];
                                        }
                                        c.plane[(gy + y) * pw + gx + x] = (s + 128.5).clamp(0.0, 255.0) as u8;
                                    }
                                }
                            }
                        }
                    }
                }
                // Colour conversion. Subsampled chroma is upsampled with a centred bilinear
                // (triangle) filter, matching libjpeg's default "fancy upsampling".
                let nc = comps.len();
                let mut data = vec![0u8; w * h * nc];
                let transform = adobe_transform.map_or(nc == 3, |t| t != 0);
                let fetch = |c: &Comp, x: usize, y: usize| -> f32 {
                    let pw = c.bw * 8;
                    if c.h == hmax && c.v == vmax {
                        return c.plane[y * pw + x] as f32;
                    }
                    let cw = (w * c.h).div_ceil(hmax).max(1);
                    let ch = (h * c.v).div_ceil(vmax).max(1);
                    let fx = ((x as f32 + 0.5) * c.h as f32 / hmax as f32 - 0.5).clamp(0.0, (cw - 1) as f32);
                    let fy = ((y as f32 + 0.5) * c.v as f32 / vmax as f32 - 0.5).clamp(0.0, (ch - 1) as f32);
                    let (x0, y0) = (fx as usize, fy as usize);
                    let (x1, y1) = ((x0 + 1).min(cw - 1), (y0 + 1).min(ch - 1));
                    let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
                    let s = |xx: usize, yy: usize| c.plane[yy * pw + xx] as f32;
                    let top = s(x0, y0) * (1.0 - tx) + s(x1, y0) * tx;
                    let bot = s(x0, y1) * (1.0 - tx) + s(x1, y1) * tx;
                    top * (1.0 - ty) + bot * ty
                };
                for y in 0..h {
                    for x in 0..w {
                        let mut s = [0f32; 3];
                        for (ci, c) in comps.iter().enumerate() {
                            s[ci] = fetch(c, x, y);
                        }
                        let o = (y * w + x) * nc;
                        if nc == 1 {
                            data[o] = s[0] as u8;
                        } else if transform {
                            let (yy, cb, cr) = (s[0], s[1] - 128.0, s[2] - 128.0);
                            data[o] = (yy + 1.402 * cr).round().clamp(0.0, 255.0) as u8;
                            data[o + 1] = (yy - 0.344_136 * cb - 0.714_136 * cr).round().clamp(0.0, 255.0) as u8;
                            data[o + 2] = (yy + 1.772 * cb).round().clamp(0.0, 255.0) as u8;
                        } else {
                            data[o] = s[0] as u8;
                            data[o + 1] = s[1] as u8;
                            data[o + 2] = s[2] as u8;
                        }
                    }
                }
                return Ok(Image8 { width: w, height: h, channels: nc, data });
            }
            _ => {}
        }
        p += len;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_roundtrip_with_forma_encoder() {
        let (w, h) = (37u32, 23u32);
        let mut rgb = Vec::new();
        for y in 0..h {
            for x in 0..w {
                rgb.extend_from_slice(&[(x * 7) as u8, (y * 11) as u8, ((x ^ y) * 5) as u8]);
            }
        }
        let png = forma_core::render::encode_png_rgb(w, h, &rgb);
        let img = decode(&png).expect("decode");
        assert_eq!((img.width, img.height, img.channels), (w as usize, h as usize, 3));
        assert_eq!(img.data, rgb);
    }

    #[test]
    fn rejects_garbage() {
        assert!(decode(b"not an image").is_err());
        assert!(decode(&[0xFF, 0xD8, 0xFF, 0xD9]).is_err());
    }
}
