//! Bounds-checked field access over borrowed object file bytes.

/// Byte order of multi-byte header fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Endian {
    Little,
    Big,
}

impl Endian {
    pub(super) fn u16(self, bytes: &[u8], offset: usize) -> u16 {
        let raw = array(bytes, offset);
        match self {
            Endian::Little => u16::from_le_bytes(raw),
            Endian::Big => u16::from_be_bytes(raw),
        }
    }

    pub(super) fn u32(self, bytes: &[u8], offset: usize) -> u32 {
        let raw = array(bytes, offset);
        match self {
            Endian::Little => u32::from_le_bytes(raw),
            Endian::Big => u32::from_be_bytes(raw),
        }
    }

    pub(super) fn u64(self, bytes: &[u8], offset: usize) -> u64 {
        let raw = array(bytes, offset);
        match self {
            Endian::Little => u64::from_le_bytes(raw),
            Endian::Big => u64::from_be_bytes(raw),
        }
    }

    pub(super) fn i32(self, bytes: &[u8], offset: usize) -> i32 {
        self.u32(bytes, offset) as i32
    }

    pub(super) fn i64(self, bytes: &[u8], offset: usize) -> i64 {
        self.u64(bytes, offset) as i64
    }
}

/// Copies `N` bytes starting at `offset`, or zeros when the range is out of bounds.
pub(super) fn array<const N: usize>(bytes: &[u8], offset: usize) -> [u8; N] {
    bytes
        .get(offset..)
        .and_then(|tail| tail.first_chunk::<N>())
        .copied()
        .unwrap_or([0; N])
}

/// Returns the byte at `offset`, or zero when out of bounds.
pub(super) fn byte(bytes: &[u8], offset: usize) -> u8 {
    bytes.get(offset).copied().unwrap_or(0)
}

/// Returns `size` bytes at `offset`; an empty range always succeeds.
pub(super) fn bytes_at(data: &[u8], offset: u64, size: u64) -> Option<&[u8]> {
    if size == 0 {
        return Some(&[]);
    }
    let offset = usize::try_from(offset).ok()?;
    let size = usize::try_from(size).ok()?;
    data.get(offset..)?.get(..size)
}

/// Returns `count` consecutive records of `size` bytes at `offset`.
pub(super) fn slice_at(data: &[u8], offset: u64, count: usize, size: usize) -> Option<&[u8]> {
    let total = count.checked_mul(size)?;
    bytes_at(data, offset, total as u64)
}

/// Returns record `index` of a table of `size`-byte records.
pub(super) fn record(table: &[u8], index: usize, size: usize) -> Option<&[u8]> {
    let start = index.checked_mul(size)?;
    table.get(start..)?.get(..size)
}

/// Finds the first NUL byte, scanning 32-byte blocks and then 8-byte words.
pub(super) fn find_nul(bytes: &[u8]) -> Option<usize> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    let zeros = |word: &[u8]| {
        let word = u64::from_le_bytes(array(word, 0));
        word.wrapping_sub(LO) & !word & HI
    };
    let mut start = 0;
    let mut rest = bytes;
    while let Some(block) = rest.get(..32) {
        if zeros(&block[..8]) | zeros(&block[8..16]) | zeros(&block[16..24]) | zeros(&block[24..]) != 0 {
            break;
        }
        start += 32;
        rest = &rest[32..];
    }
    while let Some(word) = rest.get(..8) {
        let mask = zeros(word);
        if mask != 0 {
            return Some(start + (mask.trailing_zeros() / 8) as usize);
        }
        start += 8;
        rest = &rest[8..];
    }
    rest.iter().position(|&b| b == 0).map(|pos| start + pos)
}

/// Returns the bytes before the first NUL, or all of them.
pub(super) fn until_nul(bytes: &[u8]) -> &[u8] {
    match find_nul(bytes) {
        Some(end) => bytes.get(..end).unwrap_or(bytes),
        None => bytes,
    }
}

pub(super) fn utf8(bytes: &[u8]) -> Option<&str> {
    std::str::from_utf8(bytes).ok()
}

/// A table of NUL-terminated strings addressed by offset from `start`.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct StrTab<'a> {
    data: Option<&'a [u8]>,
    start: u64,
    end: u64,
}

impl<'a> StrTab<'a> {
    pub(super) fn new(data: &'a [u8], start: u64, end: u64) -> Self {
        Self {
            data: Some(data),
            start,
            end,
        }
    }

    pub(super) fn get(&self, offset: u32) -> Option<&'a [u8]> {
        let data = self.data?;
        let start = self.start.checked_add(u64::from(offset))?;
        let start = usize::try_from(start).ok()?;
        let end = usize::try_from(self.end).ok()?;
        let bytes = data.get(start..end)?;
        bytes.get(..find_nul(bytes)?)
    }
}

/// A forward-only reader that empties itself on a short read.
#[derive(Debug, Clone, Copy)]
pub(super) struct Cursor<'a>(pub(super) &'a [u8]);

impl<'a> Cursor<'a> {
    pub(super) fn take(&mut self, count: usize) -> Option<&'a [u8]> {
        match self.0.split_at_checked(count) {
            Some((head, tail)) => {
                self.0 = tail;
                Some(head)
            }
            None => {
                self.0 = &[];
                None
            }
        }
    }

    pub(super) fn byte(&mut self) -> Option<u8> {
        self.take(1).map(|b| byte(b, 0))
    }

    pub(super) fn uleb128(&mut self) -> Option<u64> {
        let mut result = 0u64;
        let mut shift = 0u32;
        loop {
            let b = self.byte()?;
            if shift == 63 && b != 0x00 && b != 0x01 {
                return None;
            }
            result |= u64::from(b & 0x7f) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                return Some(result);
            }
        }
    }

    pub(super) fn sleb128(&mut self) -> Option<i64> {
        let mut result = 0i64;
        let mut shift = 0u32;
        loop {
            let b = self.byte()?;
            if shift == 63 && b != 0x00 && b != 0x7f {
                return None;
            }
            result |= i64::from(b & 0x7f) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                if shift < 64 && b & 0x40 != 0 {
                    result |= !0 << shift;
                }
                return Some(result);
            }
        }
    }
}
