//! When retaining an effect result itself exceeds the budget, a smaller
//! downstream summary can still be sufficient. Find the minimum byte cut
//! between required coefficients and non-replayable producers.
use super::Program;
use crate::ir::{PartialEvalRule, residual::bytes};
use crate::{Error, Result};
use std::collections::{BTreeMap, VecDeque};

pub(super) fn required_cut(p: &Program, roots: &[usize], limit: usize) -> Result<Vec<bool>> {
    let n = p.inputs().len();
    let count = p.body.uses.len();
    let source = 2 * count;
    let sink = source + 1;
    let unbounded = limit as u128 + 1;
    let mut edges = vec![BTreeMap::new(); sink + 1];
    // Split each definition into an in/out pair. Only their connecting
    // edge can be cut, at the cost of retaining this value.
    for &id in roots {
        edges[source].insert(2 * id, unbounded);
    }
    for (i, s) in p.body.steps.iter().enumerate() {
        let id = n + i;
        let v = 2 * id;
        edges[v].insert(v + 1, bytes(&s.spec) as u128);
        if s.op.rule().partial_eval == PartialEvalRule::Runtime {
            edges[v + 1].insert(sink, unbounded);
        } else {
            for &arg in &s.args {
                edges[v + 1].insert(2 * arg, unbounded);
            }
        }
    }
    let mut flow = 0;
    loop {
        let mut parent = vec![None; edges.len()];
        parent[source] = Some(source);
        let mut queue = VecDeque::from([source]);
        while let Some(v) = queue.pop_front() {
            if v == sink {
                break;
            }
            for (&w, &cap) in &edges[v] {
                if cap != 0 && parent[w].is_none() {
                    parent[w] = Some(v);
                    queue.push_back(w)
                }
            }
        }
        if parent[sink].is_none() {
            return Ok((0..count)
                .map(|id| parent[2 * id].is_some() && parent[2 * id + 1].is_none())
                .collect());
        }
        let mut delta = unbounded;
        let mut v = sink;
        while v != source {
            let u = parent[v].expect("augmenting path");
            delta = delta.min(edges[u][&v]);
            v = u;
        }
        flow += delta;
        if flow > limit as u128 {
            return Err(Error::InvalidArgument {
                op: "linearize",
                reason: "memory budget cannot retain required effect or region results",
            });
        }
        v = sink;
        while v != source {
            let u = parent[v].expect("augmenting path");
            *edges[u].get_mut(&v).expect("path edge") -= delta;
            *edges[v].entry(u).or_default() += delta;
            v = u;
        }
    }
}
