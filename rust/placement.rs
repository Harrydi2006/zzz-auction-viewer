use super::particles::Stream;
fn mask(pair: &[u64; 2]) -> u128 {
    pair[0] as u128 | ((pair[1] as u128) << 64)
}
#[no_mangle]
pub unsafe extern "C" fn place_rectangles(
    rows: usize,
    cols: usize,
    steps: usize,
    nmarks: usize,
    catalog: usize,
    free: *const [u64; 2],
    ids: *const u16,
    order: *const u16,
    shape: *const [u64; 6],
    allowed: *const [u64; 2],
    state: *mut [u32; 625],
    at: *mut i16,
    keep: *mut u8,
) {
    let mut stream = Stream(&mut *state);
    'row: for i in 0..rows {
        let mut space = mask(&*free);
        for step in 0..steps {
            let j = *order.add(i * steps + step) as usize;
            let p = i * cols + j;
            let id = *ids.add(p) as usize;
            let a = &*shape.add(id);
            if a[0] == 0 {
                break;
            }
            let mut block = space;
            let mut avail = (a[2] as u128) | ((a[3] as u128) << 64);
            if step < nmarks {
                block |= 1u128 << *at.add(p);
                avail &= mask(&*allowed.add(j * catalog + id));
            }
            let mut line = block;
            for k in 1..a[0] {
                line &= block >> k
            }
            for k in 0..a[1] {
                avail &= line >> (12 * k)
            }
            if avail == 0 {
                continue 'row;
            }
            let mut bit = stream.word() >> 30;
            while bit >= 2 {
                bit = stream.word() >> 30
            }
            let loc = if bit == 1 {
                avail.trailing_zeros()
            } else {
                127 - avail.leading_zeros()
            };
            *at.add(p) = loc as i16;
            let rect = (a[4] as u128) | ((a[5] as u128) << 64);
            space &= !(rect << loc);
        }
        *keep.add(i) = 1;
    }
}
#[cfg(windows)]
#[no_mangle]
pub unsafe extern "C" fn memset(dst: *mut core::ffi::c_void, c: i32, n: usize) -> *mut core::ffi::c_void {
    for i in 0..n {
        dst.cast::<u8>().add(i).write_volatile(c as u8);
    }
    dst
}
