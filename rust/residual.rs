// Exact price suffixes for valuation.constraints.draw. The same graph,
// budget, branch order and random variates are used by the Python reference.
// A suffix is (pool, tail). A state is (suffix, remaining count), where
// -1 means the count is unrestricted. Prices are in 50-coin units.
extern crate core;
use self::core::slice::{from_raw_parts as read, from_raw_parts_mut as write};

type Node = [u32; 4]; // tail, length, first option, end option
type OptionRow = [f64; 2]; // price, probability
type Span = [u32; 4]; // epoch, arena offset, length, first reachable word
type Entry = [u64; 2]; // tagged residual, IEEE-754 bits
type Result<T> = core::result::Result<T, i32>;

struct Search<'a> {
    nodes: &'a [Node],
    opts: &'a [OptionRow],
    spans: &'a mut [Span],
    arena: &'a mut [u64],
    memo: &'a mut [Entry],
    stride: usize,
    limit: usize,
    budget: i64,
    used: usize,
    epoch: u32,
    stop: extern "C" fn() -> i32,
}

impl Search<'_> {
    fn state(&self, node: usize, count: i32) -> usize {
        if node == 0 {
            return 1;
        }
        node * self.stride + (count + 1) as usize
    }

    fn hit(&self, id: usize, s: usize) -> bool {
        let [_, offset, words, first] = self.spans[id];
        let word = (s / 64).wrapping_sub(first as usize);
        word < words as usize && self.arena[offset as usize + word] & (1u64 << (s % 64)) != 0
    }

    fn reach(&mut self, node: usize, n: i32) -> Result<usize> {
        if n > self.nodes[node][1] as i32 {
            return Ok(0);
        }
        if node == 0 {
            return Ok(1);
        }
        let id = self.state(node, n);
        if self.spans[id][0] == self.epoch {
            return Ok(id);
        }
        self.budget -= 1 + (self.limit / 2000) as i64;
        if self.budget < 0 {
            return Err(1);
        }
        let [tail, _, a, b] = self.nodes[node];
        // Omit the entire unreachable low-price prefix for each count.
        let mut lo = 1 + self.limit / 64;
        let mut hi = 0;
        // Only two possible child counts. Compute both before reserving
        // output space. The empty and terminal spans live at indices 0,1.
        let mut children = [0usize; 2];
        for j in a..b {
            let d = self.opts[j as usize][0] as usize;
            if d > self.limit || (n == 0 && d != 0) {
                continue;
            }
            let pos = (d != 0) as usize;
            let child = self.reach(tail as usize, n - (pos != 0 && n > 0) as i32)?;
            children[pos] = child;
            let words = self.spans[child][2] as usize;
            if words != 0 {
                let first = self.spans[child][3] as usize;
                lo = lo.min(first + d / 64);
                hi = hi.max(first + words + (d + 63) / 64);
            }
        }
        hi = hi.min(1 + self.limit / 64);
        let mut width = hi.saturating_sub(lo);
        let base = self.used;
        if base + width > self.arena.len() {
            return Err(2);
        }
        let (below, above) = self.arena.split_at_mut(base);
        let out = &mut above[..width];
        out.fill(0);
        for opt in &self.opts[a as usize..b as usize] {
            let d = opt[0] as usize;
            let [_, offset, words, first] = self.spans[children[(d != 0) as usize]];
            let start = d / 64 + first as usize;
            if d > self.limit || start >= hi || words == 0 {
                continue;
            }
            let dest = &mut out[start - lo..];
            let size = dest.len().min(words as usize);
            let src = &below[offset as usize..offset as usize + size];
            let shift = d % 64;
            if shift == 0 {
                for (to, x) in dest.iter_mut().zip(src) {
                    *to |= *x;
                }
            } else {
                let mut carry = 0;
                for (to, x) in dest.iter_mut().zip(src) {
                    *to |= (*x << shift) | carry;
                    carry = *x >> (64 - shift);
                }
                if size < dest.len() {
                    dest[size] |= carry;
                }
            }
        }
        if width != 0 && hi == 1 + self.limit / 64 {
            out[width - 1] &= u64::MAX >> (63 - self.limit % 64);
        }
        while width > 0 && out[width - 1] == 0 {
            width -= 1;
        }
        self.used += width;
        self.spans[id] = [self.epoch, base as u32, width as u32, lo as u32];
        Ok(id)
    }

    fn weight(&mut self, node: usize, n: i32, s: usize) -> Result<f64> {
        if node == 0 {
            return Ok(1.);
        }
        let key = ((self.epoch as u64) << 43) | ((self.state(node, n) as u64) << 19) | s as u64;
        let mask = self.memo.len() - 1;
        let mut slot = (key.wrapping_mul(0x9e3779b97f4a7c15)
            >> (64 - self.memo.len().trailing_zeros())) as usize;
        while (self.memo[slot][0] >> 43) == self.epoch as u64 {
            if self.memo[slot][0] == key {
                return Ok(f64::from_bits(self.memo[slot][1]));
            }
            slot = (slot + 1) & mask;
        }
        self.budget -= 1;
        if self.budget < 0 {
            return Err(1);
        }
        if self.budget % 1024 == 0 && (self.stop)() != 0 {
            return Err(3);
        }
        // Reserve before descending. Suffix length decreases strictly.
        self.memo[slot][0] = key;
        let [tail, _, a, b] = self.nodes[node];
        let mut value = 0.;
        for j in a..b {
            let [cost, pr] = self.opts[j as usize];
            let d = cost as usize;
            if d > s || (n == 0 && d != 0) {
                continue;
            }
            let k = n - (n > 0 && d != 0) as i32;
            if k > self.nodes[tail as usize][1] as i32 {
                continue;
            }
            if self.hit(self.state(tail as usize, k), s - d) {
                value += pr * self.weight(tail as usize, k, s - d)?;
            }
        }
        self.memo[slot][1] = value.to_bits();
        Ok(value)
    }

    fn run(&mut self, root: usize, guide: i32, rows: &mut [f64], cols: usize) -> Result<()> {
        for row in rows.chunks_exact_mut(cols) {
            let mut node = root;
            let mut n = row[0] as i32;
            let mut s = row[1] as usize;
            if n < -1 || n + 1 >= self.stride as i32 || s > self.limit {
                return Err(2);
            }
            if cols == 3 {
                let id = self.reach(root, n)?;
                row[2] = if !self.hit(id, s) {
                    0.
                } else if guide > 0 {
                    1.
                } else {
                    self.weight(root, n, s)?
                };
                continue;
            }
            let mut mass = row[2];
            for u in &mut row[3..] {
                let [tail, _, a, b] = self.nodes[node];
                let mut total = 0.;
                let exact = guide == 0 || n <= guide;
                let mut threshold = *u;
                if guide == 0 {
                    threshold *= self.weight(node, n, s)?;
                }
                let mut pick = None;
                // A guided step needs its normalization before sampling.
                // Read the same cached weights a second time in catalogue order.
                for pass in (if guide == 0 { 1 } else { 0 })..=1 {
                    let mut cdf = 0.;
                    for j in a..b {
                        let [cost, pr] = self.opts[j as usize];
                        let d = cost as usize;
                        if d > s || (n == 0 && d != 0) {
                            continue;
                        }
                        let k = n - (n > 0 && d != 0) as i32;
                        if k > self.nodes[tail as usize][1] as i32
                            || !self.hit(self.state(tail as usize, k), s - d)
                        {
                            continue;
                        }
                        let w = if exact {
                            self.weight(tail as usize, k, s - d)?
                        } else {
                            1.
                        };
                        if guide == 0 {
                            threshold -= pr * w;
                        } else {
                            cdf += pr * w;
                        }
                        if pass == 1
                            && (if guide == 0 {
                                threshold < 0.
                            } else {
                                threshold < cdf
                            })
                        {
                            pick = Some((j, k, s - d, w));
                            break;
                        }
                    }
                    if pass == 0 {
                        total = cdf;
                        threshold *= total;
                    }
                }
                let (j, k, remaining, w) = pick.ok_or(2)?;
                if guide != 0 {
                    mass *= total / w;
                }
                *u = j as f64;
                n = k;
                s = remaining;
                node = tail as usize;
            }
            row[2] = mass;
            if s != 0 || n > 0 || node != 0 {
                return Err(2);
            }
        }
        Ok(())
    }
}

// SAFETY: valuation/kernels.py supplies disjoint contiguous NumPy arrays,
// valid suffix DAG/indices and a power-of-two memo larger than the node budget.
// Head fields: nodes, options, stride, limit, budget, arena size, used words,
// epoch, hash size, root, guide depth (0 for exact), rows, columns.
#[no_mangle]
pub unsafe extern "C" fn residual_prices(
    head: *mut i64,
    nodes: *const Node,
    opts: *const OptionRow,
    spans: *mut Span,
    arena: *mut u64,
    memo: *mut Entry,
    data: *mut f64,
    stop: extern "C" fn() -> i32,
) -> i32 {
    let h = write(head, 13);
    let size = h[0] as usize;
    let stride = h[2] as usize;
    let mut search = Search {
        nodes: read(nodes, size),
        opts: read(opts, h[1] as usize),
        spans: write(spans, size * stride),
        arena: write(arena, h[5] as usize),
        memo: write(memo, h[8] as usize),
        stride,
        limit: h[3] as usize,
        budget: h[4],
        used: h[6] as usize,
        epoch: h[7] as u32,
        stop,
    };
    let cols = h[12] as usize;
    let result = search.run(
        h[9] as usize,
        h[10] as i32,
        write(data, h[11] as usize * cols),
        cols,
    );
    h[4] = search.budget;
    h[6] = search.used as i64;
    match result {
        Ok(()) => 0,
        Err(code) => code,
    }
}
