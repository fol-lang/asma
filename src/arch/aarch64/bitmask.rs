/// Encodes a 32-bit or 64-bit ARMv8 logical bitmask immediate as `(n, immr, imms)`.
pub fn encode_bitmask_imm(mut value: u64, is_64: bool) -> Option<(u32, u32, u32)> {
    if !is_64 {
        let lo = value as u32;
        if lo == 0 || lo == u32::MAX {
            return None;
        }
        value = (lo as u64) | ((lo as u64) << 32);
    } else if value == 0 || value == u64::MAX {
        return None;
    }

    let mut size = 64u32;
    while size > 2 {
        let half = size / 2;
        let mask = (1u64 << half) - 1;
        if (value & mask) == ((value >> half) & mask) {
            size = half;
        } else {
            break;
        }
    }

    let mask = if size == 64 {
        u64::MAX
    } else {
        (1u64 << size) - 1
    };
    let elem = value & mask;

    // Rotate element until LSB is 1 and MSB is 0 (contiguous run of ones from bit 0).
    let mut rot = 0u32;
    let mut rotated = elem;
    let msb = 1u64 << (size - 1);
    while rot < size {
        if (rotated & 1) == 1 && (rotated & msb) == 0 {
            break;
        }
        rotated = ((rotated >> 1) | ((rotated & 1) << (size - 1))) & mask;
        rot += 1;
    }
    if rot == size {
        return None;
    }

    let ones = rotated.count_ones();
    let expected = (1u64 << ones) - 1;
    if rotated != expected {
        return None;
    }

    let n = if size == 64 { 1 } else { 0 };
    let immr = (size - rot) % size;
    let imms = ((!((size << 1) - 1)) & 0x3f) | (ones - 1);
    Some((n, immr & 0x3f, imms & 0x3f))
}

/// Decodes an ARMv8 `(n, immr, imms)` logical bitmask immediate back to its integer value.
pub fn decode_bitmask_imm(n: u32, immr: u32, imms: u32, is_64: bool) -> Option<u64> {
    let combined = ((n & 1) << 6) | ((!imms) & 0x3f);
    let len = 31 - combined.leading_zeros();
    if len < 1 || (!is_64 && n != 0) {
        return None;
    }
    let esize = 1u32 << len;
    let levels = esize - 1;
    let s = imms & levels;
    let r = immr & levels;
    if s == levels {
        return None;
    }
    let welem = if s + 1 == 64 {
        u64::MAX
    } else {
        (1u64 << (s + 1)) - 1
    };
    let emask = if esize == 64 {
        u64::MAX
    } else {
        (1u64 << esize) - 1
    };
    let rot_elem = if r == 0 {
        welem
    } else {
        ((welem >> r) | (welem << (esize - r))) & emask
    };
    let mut out = 0u64;
    let mut shift = 0u32;
    let total = if is_64 { 64 } else { 32 };
    while shift < total {
        out |= rot_elem << shift;
        shift += esize;
    }
    Some(out)
}
