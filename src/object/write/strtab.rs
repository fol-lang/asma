use std::collections::HashMap;

/// Deduplicated string table whose strings share common suffixes when written.
#[derive(Default)]
pub(super) struct StringTable<'a> {
    strings: Vec<&'a [u8]>,
    ids: HashMap<&'a [u8], usize>,
    offsets: Vec<usize>,
}

impl<'a> StringTable<'a> {
    pub fn add(&mut self, string: &'a [u8]) -> usize {
        assert!(self.offsets.is_empty());
        assert!(!string.contains(&0));
        if let Some(&id) = self.ids.get(string) {
            return id;
        }
        let id = self.strings.len();
        self.strings.push(string);
        self.ids.insert(string, id);
        id
    }

    pub fn get_offset(&self, id: usize) -> usize {
        self.offsets[id]
    }

    pub fn write(&mut self, base: usize, w: &mut Vec<u8>) {
        assert!(self.offsets.is_empty());

        let mut ids: Vec<usize> = (0..self.strings.len()).collect();
        sort(&mut ids, 1, &self.strings);

        self.offsets = vec![0; ids.len()];
        let mut offset = base;
        let mut previous: &[u8] = &[];
        for id in ids {
            let string = self.strings[id];
            if previous.ends_with(string) {
                self.offsets[id] = offset - string.len() - 1;
            } else {
                self.offsets[id] = offset;
                w.extend_from_slice(string);
                w.push(0);
                offset += string.len() + 1;
                previous = string;
            }
        }
    }
}

/// Multi-key quicksort comparing from the end of each string, longer strings first,
/// so that a string that is a suffix of another directly follows it.
fn sort(mut ids: &mut [usize], mut pos: usize, strings: &[&[u8]]) {
    loop {
        if ids.len() <= 1 {
            return;
        }

        let pivot = byte(ids[0], pos, strings);
        let mut lower = 0;
        let mut upper = ids.len();
        let mut i = 1;
        while i < upper {
            let b = byte(ids[i], pos, strings);
            if b > pivot {
                ids.swap(lower, i);
                lower += 1;
                i += 1;
            } else if b < pivot {
                upper -= 1;
                ids.swap(upper, i);
            } else {
                i += 1;
            }
        }

        sort(&mut ids[..lower], pos, strings);
        sort(&mut ids[upper..], pos, strings);

        if pivot == 0 {
            return;
        }
        ids = &mut ids[lower..upper];
        pos += 1;
    }
}

fn byte(id: usize, pos: usize, strings: &[&[u8]]) -> u8 {
    let string = strings[id];
    let len = string.len();
    if len >= pos {
        string[len - pos]
    } else {
        0
    }
}

