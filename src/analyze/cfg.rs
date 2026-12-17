use crate::arch::inst_effects;
use crate::ir::{Function, FunctionItem};
use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BasicBlock {
    pub id: usize,
    pub label: Option<String>,
    pub item_indices: Vec<usize>,
    pub successors: Vec<usize>,
    pub ends_with_ret: bool,
    pub ends_with_uncond_jump: bool,
    pub falls_off_end: bool,
    pub reachable: bool,
}
crate::json_struct! {
    BasicBlock {
        id: "id",
        label: "label",
        item_indices: "item_indices",
        successors: "successors",
        ends_with_ret: "ends_with_ret",
        ends_with_uncond_jump: "ends_with_uncond_jump",
        falls_off_end: "falls_off_end",
        reachable: "reachable",
    }
}

#[derive(Debug, Clone, Default)]
pub struct Cfg {
    pub blocks: Vec<BasicBlock>,
    pub label_to_block: HashMap<String, usize>,
    pub undefined_labels: Vec<(String, usize)>,
}
crate::json_struct! {
    Cfg {
        blocks: "blocks",
        label_to_block: "label_to_block",
        undefined_labels: "undefined_labels",
    }
}

/// Builds a basic-block control-flow graph for a function.
pub fn build_cfg(func: &Function) -> Cfg {
    let mut blocks: Vec<BasicBlock> = Vec::new();
    let mut label_to_block: HashMap<String, usize> = HashMap::new();
    let mut cur_label: Option<String> = Some("<entry>".to_string());
    let mut cur_items: Vec<usize> = Vec::new();

    let flush = |blocks: &mut Vec<BasicBlock>,
                 label_to_block: &mut HashMap<String, usize>,
                 cur_label: &mut Option<String>,
                 cur_items: &mut Vec<usize>,
                 ends_ret: bool,
                 ends_ujmp: bool| {
        if cur_items.is_empty() && cur_label.is_none() {
            return;
        }
        let id = blocks.len();
        if let Some(lbl) = cur_label.as_ref() {
            if lbl != "<entry>" {
                label_to_block.insert(lbl.clone(), id);
            }
        }
        blocks.push(BasicBlock {
            id,
            label: cur_label.take(),
            item_indices: std::mem::take(cur_items),
            successors: Vec::new(),
            ends_with_ret: ends_ret,
            ends_with_uncond_jump: ends_ujmp,
            falls_off_end: false,
            reachable: false,
        });
    };

    for (idx, item) in func.items.iter().enumerate() {
        match item {
            FunctionItem::Label { name, .. } => {
                if !cur_items.is_empty() {
                    flush(&mut blocks, &mut label_to_block, &mut cur_label, &mut cur_items, false, false);
                } else if let Some(prev) = cur_label.as_ref() {
                    if prev != "<entry>" {
                        label_to_block.insert(prev.clone(), blocks.len());
                    }
                }
                cur_label = Some(name.clone());
                label_to_block.insert(name.clone(), blocks.len());
            }
            FunctionItem::Inst(inst) => {
                let fx = inst_effects(inst);
                cur_items.push(idx);
                if fx.is_ret || fx.is_branch {
                    flush(
                        &mut blocks,
                        &mut label_to_block,
                        &mut cur_label,
                        &mut cur_items,
                        fx.is_ret,
                        fx.is_unconditional_jump,
                    );
                }
            }
            FunctionItem::Align { .. } | FunctionItem::Data(_) => {}
        }
    }
    if !cur_items.is_empty() || blocks.is_empty() {
        flush(&mut blocks, &mut label_to_block, &mut cur_label, &mut cur_items, false, false);
    }

    let mut undefined_labels = Vec::new();
    let total = blocks.len();
    for b_idx in 0..total {
        let mut succs = Vec::new();
        let last_inst = blocks[b_idx]
            .item_indices
            .last()
            .and_then(|&i| match &func.items[i] {
                FunctionItem::Inst(inst) => Some((i, inst)),
                _ => None,
            });
        if let Some((item_idx, inst)) = last_inst {
            let fx = inst_effects(inst);
            if let Some(target) = fx.branch_target {
                if let Some(&tb) = label_to_block.get(&target) {
                    succs.push(tb);
                } else if target.starts_with('.') {
                    undefined_labels.push((target, item_idx));
                }
            }
            if !fx.is_ret && !fx.is_unconditional_jump {
                if b_idx + 1 < total {
                    succs.push(b_idx + 1);
                } else {
                    blocks[b_idx].falls_off_end = true;
                }
            }
        } else if b_idx + 1 < total {
            succs.push(b_idx + 1);
        } else {
            blocks[b_idx].falls_off_end = true;
        }
        blocks[b_idx].successors = succs;
    }

    // BFS reachability from block 0
    if !blocks.is_empty() {
        let mut visited = HashSet::new();
        let mut q = VecDeque::new();
        visited.insert(0usize);
        q.push_back(0usize);
        while let Some(id) = q.pop_front() {
            blocks[id].reachable = true;
            for &s in &blocks[id].successors {
                if visited.insert(s) {
                    q.push_back(s);
                }
            }
        }
    }

    Cfg {
        blocks,
        label_to_block,
        undefined_labels,
    }
}
