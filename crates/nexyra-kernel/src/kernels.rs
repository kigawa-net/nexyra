//! 要素演算カーネルの SPIR-V 生成。契約の詳細はクレート直下のドキュメントを参照。

use crate::spirv::{BuiltIn, Id, SpirvBuilder, StorageClass, VERSION_1_3};

/// カーネルのワークグループサイズ（X 方向）。契約の一部。
pub const LOCAL_SIZE_X: u32 = 64;

/// matmul カーネルのワークグループサイズ（X 方向 = 列）。契約の一部。
pub const MATMUL_LOCAL_X: u32 = 16;
/// matmul カーネルのワークグループサイズ（Y 方向 = 行）。契約の一部。
pub const MATMUL_LOCAL_Y: u32 = 16;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Add,
    Mul,
    Relu,
    Scale,
}

impl Kind {
    fn has_b(self) -> bool {
        matches!(self, Kind::Add | Kind::Mul)
    }
}

fn build(kind: Kind) -> Vec<u32> {
    let mut b = SpirvBuilder::new(VERSION_1_3);

    let void = b.type_void();
    let boolean = b.type_bool();
    let u32t = b.type_u32();
    let f32t = b.type_f32();
    let fn_void = b.type_function(void, &[]);

    // std430 の storage buffer: struct { float data[]; }（Block, stride 4, offset 0）。
    let rt_array = b.type_runtime_array(f32t);
    b.decorate_array_stride(rt_array, 4);
    let sb_struct = b.type_struct(&[rt_array]);
    b.decorate_block(sb_struct);
    b.decorate_member_offset(sb_struct, 0, 0);
    let sb_ptr = b.type_pointer(StorageClass::StorageBuffer, sb_struct);
    let sb_f32_ptr = b.type_pointer(StorageClass::StorageBuffer, f32t);

    // Push constant: scale のみ { uint count; float factor; }、他は { uint count; }。
    let pc_struct = if kind == Kind::Scale {
        let s = b.type_struct(&[u32t, f32t]);
        b.decorate_member_offset(s, 1, 4);
        s
    } else {
        b.type_struct(&[u32t])
    };
    b.decorate_block(pc_struct);
    b.decorate_member_offset(pc_struct, 0, 0);
    let pc_ptr = b.type_pointer(StorageClass::PushConstant, pc_struct);
    let pc_u32_ptr = b.type_pointer(StorageClass::PushConstant, u32t);
    let pc_f32_ptr = b.type_pointer(StorageClass::PushConstant, f32t);

    // GlobalInvocationId: uvec3 の Input。
    let uvec3 = b.type_vector(u32t, 3);
    let gid_ptr = b.type_pointer(StorageClass::Input, uvec3);
    let gid_u32_ptr = b.type_pointer(StorageClass::Input, u32t);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let zero_f = b.const_f32(0.0);

    let gid_var = b.variable(gid_ptr, StorageClass::Input);
    b.decorate_builtin(gid_var, BuiltIn::GlobalInvocationId);

    let pc_var = b.variable(pc_ptr, StorageClass::PushConstant);

    let buffer = |b: &mut SpirvBuilder, binding: u32| -> Id {
        let v = b.variable(sb_ptr, StorageClass::StorageBuffer);
        b.decorate_descriptor_set(v, 0);
        b.decorate_binding(v, binding);
        v
    };
    let buf_a = buffer(&mut b, 0);
    let buf_b = kind.has_b().then(|| buffer(&mut b, 1));
    let buf_out = buffer(&mut b, 2);

    let main = b.begin_function(void, fn_void);
    let entry = b.new_label();
    let then_l = b.new_label();
    let merge_l = b.new_label();

    b.place_label(entry);
    let gid_p = b.access_chain(gid_u32_ptr, gid_var, &[c0]);
    let gid = b.load(u32t, gid_p);
    let count_p = b.access_chain(pc_u32_ptr, pc_var, &[c0]);
    let count = b.load(u32t, count_p);
    let in_range = b.ult(boolean, gid, count);
    b.selection_merge(merge_l);
    b.branch_conditional(in_range, then_l, merge_l);

    b.place_label(then_l);
    let a_p = b.access_chain(sb_f32_ptr, buf_a, &[c0, gid]);
    let a = b.load(f32t, a_p);
    let result = match kind {
        Kind::Add | Kind::Mul => {
            let b_p = b.access_chain(sb_f32_ptr, buf_b.expect("binding 1"), &[c0, gid]);
            let bv = b.load(f32t, b_p);
            if kind == Kind::Add {
                b.fadd(f32t, a, bv)
            } else {
                b.fmul(f32t, a, bv)
            }
        }
        Kind::Relu => {
            let positive = b.ford_greater_than(boolean, a, zero_f);
            b.select(f32t, positive, a, zero_f)
        }
        Kind::Scale => {
            let f_p = b.access_chain(pc_f32_ptr, pc_var, &[c1]);
            let factor = b.load(f32t, f_p);
            b.fmul(f32t, a, factor)
        }
    };
    let out_p = b.access_chain(sb_f32_ptr, buf_out, &[c0, gid]);
    b.store(out_p, result);
    b.branch(merge_l);

    b.place_label(merge_l);
    b.ret();
    b.end_function();

    b.entry_point(main, "main", &[gid_var]);
    b.execution_mode_local_size(main, LOCAL_SIZE_X, 1, 1);
    b.finish()
}

fn build_matmul() -> Vec<u32> {
    const T: u32 = MATMUL_LOCAL_X; // タイル幅（16 x 16 正方）
    let mut b = SpirvBuilder::new(VERSION_1_3);

    let void = b.type_void();
    let boolean = b.type_bool();
    let u32t = b.type_u32();
    let f32t = b.type_f32();
    let fn_void = b.type_function(void, &[]);

    // std430 の storage buffer: struct { float data[]; }。
    let rt_array = b.type_runtime_array(f32t);
    b.decorate_array_stride(rt_array, 4);
    let sb_struct = b.type_struct(&[rt_array]);
    b.decorate_block(sb_struct);
    b.decorate_member_offset(sb_struct, 0, 0);
    let sb_ptr = b.type_pointer(StorageClass::StorageBuffer, sb_struct);
    let sb_f32_ptr = b.type_pointer(StorageClass::StorageBuffer, f32t);

    // Push constant: { uint m; uint k; uint n; }（offset 0 / 4 / 8）。
    let pc_struct = b.type_struct(&[u32t, u32t, u32t]);
    b.decorate_block(pc_struct);
    for i in 0..3 {
        b.decorate_member_offset(pc_struct, i, i * 4);
    }
    let pc_ptr = b.type_pointer(StorageClass::PushConstant, pc_struct);
    let pc_u32_ptr = b.type_pointer(StorageClass::PushConstant, u32t);

    let uvec3 = b.type_vector(u32t, 3);
    let gid_ptr = b.type_pointer(StorageClass::Input, uvec3);
    let gid_u32_ptr = b.type_pointer(StorageClass::Input, u32t);

    // 共有メモリ: float tile[T * T] を A 用・B 用に 1 つずつ（行優先 [ly * T + lx]）。
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c_t = b.const_u32(T);
    let c_tt = b.const_u32(T * T);
    let c_scope_wg = b.const_u32(2); // Scope::Workgroup
    let c_sem = b.const_u32(0x8 | 0x100); // AcquireRelease | WorkgroupMemory
    let zero_f = b.const_f32(0.0);
    let tile_ty = b.type_array(f32t, c_tt);
    let tile_ptr = b.type_pointer(StorageClass::Workgroup, tile_ty);
    let tile_f32_ptr = b.type_pointer(StorageClass::Workgroup, f32t);
    let tile_a = b.variable(tile_ptr, StorageClass::Workgroup);
    let tile_b = b.variable(tile_ptr, StorageClass::Workgroup);

    let gid_var = b.variable(gid_ptr, StorageClass::Input);
    b.decorate_builtin(gid_var, BuiltIn::GlobalInvocationId);
    let lid_var = b.variable(gid_ptr, StorageClass::Input);
    b.decorate_builtin(lid_var, BuiltIn::LocalInvocationId);
    let pc_var = b.variable(pc_ptr, StorageClass::PushConstant);
    let buffer = |b: &mut SpirvBuilder, binding: u32| -> Id {
        let v = b.variable(sb_ptr, StorageClass::StorageBuffer);
        b.decorate_descriptor_set(v, 0);
        b.decorate_binding(v, binding);
        v
    };
    let buf_a = buffer(&mut b, 0);
    let buf_b = buffer(&mut b, 1);
    let buf_c = buffer(&mut b, 2);

    let main = b.begin_function(void, fn_void);
    let entry = b.new_label();
    let header = b.new_label();
    let loop_body = b.new_label();
    let cont = b.new_label();
    let after = b.new_label();
    let store_l = b.new_label();
    let merge_l = b.new_label();
    // ループ搬送値（Phi から前方参照する）。
    let kb_next = b.reserve_value_id();
    let sum_next = b.reserve_value_id();

    // entry: 全呼び出しがバリアに到達する必要があるため、範囲外でも早期終了しない。
    b.place_label(entry);
    let gx_p = b.access_chain(gid_u32_ptr, gid_var, &[c0]);
    let col = b.load(u32t, gx_p);
    let gy_p = b.access_chain(gid_u32_ptr, gid_var, &[c1]);
    let row = b.load(u32t, gy_p);
    let lx_p = b.access_chain(gid_u32_ptr, lid_var, &[c0]);
    let lx = b.load(u32t, lx_p);
    let ly_p = b.access_chain(gid_u32_ptr, lid_var, &[c1]);
    let ly = b.load(u32t, ly_p);
    let m_p = b.access_chain(pc_u32_ptr, pc_var, &[c0]);
    let m = b.load(u32t, m_p);
    let k_p = b.access_chain(pc_u32_ptr, pc_var, &[c1]);
    let k = b.load(u32t, k_p);
    let n_p = b.access_chain(pc_u32_ptr, pc_var, &[c2]);
    let n = b.load(u32t, n_p);
    let row_ok = b.ult(boolean, row, m);
    let col_ok = b.ult(boolean, col, n);
    let row_k = b.imul(u32t, row, k);
    let ly_t = b.imul(u32t, ly, c_t);
    let my_slot = b.iadd(u32t, ly_t, lx); // ly * T + lx
    b.branch(header);

    // header: kb（k 方向のタイル先頭）と sum の Phi、kb < k で継続。
    b.place_label(header);
    let kb = b.phi(u32t, &[(c0, entry), (kb_next, cont)]);
    let sum = b.phi(f32t, &[(zero_f, entry), (sum_next, cont)]);
    let more = b.ult(boolean, kb, k);
    b.loop_merge(after, cont);
    b.branch_conditional(more, loop_body, after);

    // body: タイルを共有メモリへ。範囲外は index 0 を読んで 0 に置換する。
    b.place_label(loop_body);
    let a_col = b.iadd(u32t, kb, lx);
    let a_col_ok = b.ult(boolean, a_col, k);
    let a_ok = b.logical_and(boolean, row_ok, a_col_ok);
    let a_idx = b.iadd(u32t, row_k, a_col);
    let a_safe = b.select(u32t, a_ok, a_idx, c0);
    let a_p = b.access_chain(sb_f32_ptr, buf_a, &[c0, a_safe]);
    let a_raw = b.load(f32t, a_p);
    let a_v = b.select(f32t, a_ok, a_raw, zero_f);
    let sa_p = b.access_chain(tile_f32_ptr, tile_a, &[my_slot]);
    b.store(sa_p, a_v);

    let b_row = b.iadd(u32t, kb, ly);
    let b_row_ok = b.ult(boolean, b_row, k);
    let b_ok = b.logical_and(boolean, b_row_ok, col_ok);
    let b_rn = b.imul(u32t, b_row, n);
    let b_idx = b.iadd(u32t, b_rn, col);
    let b_safe = b.select(u32t, b_ok, b_idx, c0);
    let b_p = b.access_chain(sb_f32_ptr, buf_b, &[c0, b_safe]);
    let b_raw = b.load(f32t, b_p);
    let b_v = b.select(f32t, b_ok, b_raw, zero_f);
    let sb_p = b.access_chain(tile_f32_ptr, tile_b, &[my_slot]);
    b.store(sb_p, b_v);

    b.control_barrier(c_scope_wg, c_scope_wg, c_sem);

    // タイル内の積和を完全展開（k 昇順）: sum += tileA[ly*T + j] * tileB[j*T + lx]。
    let mut acc = sum;
    for j in 0..T {
        let cj = b.const_u32(j);
        let a_off = b.iadd(u32t, ly_t, cj);
        let ap = b.access_chain(tile_f32_ptr, tile_a, &[a_off]);
        let av = b.load(f32t, ap);
        let cjt = b.const_u32(j * T);
        let b_off = b.iadd(u32t, cjt, lx);
        let bp = b.access_chain(tile_f32_ptr, tile_b, &[b_off]);
        let bv = b.load(f32t, bp);
        let prod = b.fmul(f32t, av, bv);
        acc = if j + 1 == T {
            b.fadd_into(sum_next, f32t, acc, prod);
            sum_next
        } else {
            b.fadd(f32t, acc, prod)
        };
    }
    // 次のタイルを書く前に、全員が読み終えるまで待つ。
    b.control_barrier(c_scope_wg, c_scope_wg, c_sem);
    b.branch(cont);

    // continue: kb += T。
    b.place_label(cont);
    b.iadd_into(kb_next, u32t, kb, c_t);
    b.branch(header);

    // after: 範囲内のスレッドだけ C[row*N + col] = sum。
    b.place_label(after);
    let in_range = b.logical_and(boolean, row_ok, col_ok);
    b.selection_merge(merge_l);
    b.branch_conditional(in_range, store_l, merge_l);

    b.place_label(store_l);
    let row_n = b.imul(u32t, row, n);
    let c_idx = b.iadd(u32t, row_n, col);
    let c_p = b.access_chain(sb_f32_ptr, buf_c, &[c0, c_idx]);
    b.store(c_p, sum);
    b.branch(merge_l);

    b.place_label(merge_l);
    b.ret();
    b.end_function();

    b.entry_point(main, "main", &[gid_var, lid_var]);
    b.execution_mode_local_size(main, MATMUL_LOCAL_X, MATMUL_LOCAL_Y, 1);
    b.finish()
}

/// 32x32 タイル版 matmul のワークグループサイズ（X/Y とも。各スレッドが 2x2 出力）。
pub const MATMUL32_LOCAL: u32 = 16;
/// 32x32 タイル版 matmul のワークグループあたりの出力タイル辺長。
pub const MATMUL32_TILE: u32 = 32;
/// 32x32 タイル版 matmul の k 方向ステップ。
const MATMUL32_BK: u32 = 16;

fn build_matmul32() -> Vec<u32> {
    build_matmul32_impl(false)
}

/// `fused` が真なら binding 2 = bias、binding 3 = C で `relu(sum + bias[col])` を書く。
fn build_matmul32_impl(fused: bool) -> Vec<u32> {
    const L: u32 = MATMUL32_LOCAL;
    const TILE: u32 = MATMUL32_TILE;
    const BK: u32 = MATMUL32_BK;
    let mut b = SpirvBuilder::new(VERSION_1_3);

    let void = b.type_void();
    let boolean = b.type_bool();
    let u32t = b.type_u32();
    let f32t = b.type_f32();
    let fn_void = b.type_function(void, &[]);

    let rt_array = b.type_runtime_array(f32t);
    b.decorate_array_stride(rt_array, 4);
    let sb_struct = b.type_struct(&[rt_array]);
    b.decorate_block(sb_struct);
    b.decorate_member_offset(sb_struct, 0, 0);
    let sb_ptr = b.type_pointer(StorageClass::StorageBuffer, sb_struct);
    let sb_f32_ptr = b.type_pointer(StorageClass::StorageBuffer, f32t);

    let pc_struct = b.type_struct(&[u32t, u32t, u32t]);
    b.decorate_block(pc_struct);
    for i in 0..3 {
        b.decorate_member_offset(pc_struct, i, i * 4);
    }
    let pc_ptr = b.type_pointer(StorageClass::PushConstant, pc_struct);
    let pc_u32_ptr = b.type_pointer(StorageClass::PushConstant, u32t);

    let uvec3 = b.type_vector(u32t, 3);
    let vec_ptr = b.type_pointer(StorageClass::Input, uvec3);
    let in_u32_ptr = b.type_pointer(StorageClass::Input, u32t);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c_l = b.const_u32(L);
    let c_bk = b.const_u32(BK);
    let c_tile = b.const_u32(TILE);
    let c_scope_wg = b.const_u32(2); // Scope::Workgroup
    let c_sem = b.const_u32(0x8 | 0x100); // AcquireRelease | WorkgroupMemory
    let zero_f = b.const_f32(0.0);
    // 共有メモリ: A[TILE][BK] と B[BK][TILE]（各 512 float、行優先）。
    let c_sh = b.const_u32(TILE * BK);
    let tile_ty = b.type_array(f32t, c_sh);
    let tile_ptr = b.type_pointer(StorageClass::Workgroup, tile_ty);
    let tile_f32_ptr = b.type_pointer(StorageClass::Workgroup, f32t);
    let tile_a = b.variable(tile_ptr, StorageClass::Workgroup);
    let tile_b = b.variable(tile_ptr, StorageClass::Workgroup);

    let wg_var = b.variable(vec_ptr, StorageClass::Input);
    b.decorate_builtin(wg_var, BuiltIn::WorkgroupId);
    let lid_var = b.variable(vec_ptr, StorageClass::Input);
    b.decorate_builtin(lid_var, BuiltIn::LocalInvocationId);
    let pc_var = b.variable(pc_ptr, StorageClass::PushConstant);
    let buffer = |b: &mut SpirvBuilder, binding: u32| -> Id {
        let v = b.variable(sb_ptr, StorageClass::StorageBuffer);
        b.decorate_descriptor_set(v, 0);
        b.decorate_binding(v, binding);
        v
    };
    let buf_a = buffer(&mut b, 0);
    let buf_b = buffer(&mut b, 1);
    let (buf_bias, buf_c) = if fused {
        let bias = buffer(&mut b, 2);
        (Some(bias), buffer(&mut b, 3))
    } else {
        (None, buffer(&mut b, 2))
    };

    let main = b.begin_function(void, fn_void);
    let entry = b.new_label();
    let header = b.new_label();
    let loop_body = b.new_label();
    let cont = b.new_label();
    let after = b.new_label();
    let kb_next = b.reserve_value_id();
    let sum_next: [Id; 4] = std::array::from_fn(|_| b.reserve_value_id());

    // entry: 全スレッドがバリアに到達する必要があるので早期終了しない。
    b.place_label(entry);
    let wx_p = b.access_chain(in_u32_ptr, wg_var, &[c0]);
    let wx = b.load(u32t, wx_p);
    let wy_p = b.access_chain(in_u32_ptr, wg_var, &[c1]);
    let wy = b.load(u32t, wy_p);
    let lx_p = b.access_chain(in_u32_ptr, lid_var, &[c0]);
    let lx = b.load(u32t, lx_p);
    let ly_p = b.access_chain(in_u32_ptr, lid_var, &[c1]);
    let ly = b.load(u32t, ly_p);
    let m_p = b.access_chain(pc_u32_ptr, pc_var, &[c0]);
    let m = b.load(u32t, m_p);
    let k_p = b.access_chain(pc_u32_ptr, pc_var, &[c1]);
    let k = b.load(u32t, k_p);
    let n_p = b.access_chain(pc_u32_ptr, pc_var, &[c2]);
    let n = b.load(u32t, n_p);
    let col0 = b.imul(u32t, wx, c_tile);
    let row0 = b.imul(u32t, wy, c_tile);
    // スレッドの出力は行 {ly, ly+16}、列 {lx, lx+16}（タイル内）。
    // 隣接スレッドが隣接列を読み書きするので、グローバル/共有メモリ上で連続になる。
    let ly_h = b.iadd(u32t, ly, c_l);
    let lx_h = b.iadd(u32t, lx, c_l);
    let rows = [b.iadd(u32t, row0, ly), b.iadd(u32t, row0, ly_h)];
    let cols = [b.iadd(u32t, col0, lx), b.iadd(u32t, col0, lx_h)];
    let row_ok = [b.ult(boolean, rows[0], m), b.ult(boolean, rows[1], m)];
    let col_ok = [b.ult(boolean, cols[0], n), b.ult(boolean, cols[1], n)];
    let row_k = [b.imul(u32t, rows[0], k), b.imul(u32t, rows[1], k)];
    // 共有メモリのスロット。A[(ly + 16h) * BK + lx]、B[ly * TILE + lx + 16h]。
    let ly_bk = b.imul(u32t, ly, c_bk);
    let ly_h_bk = b.imul(u32t, ly_h, c_bk);
    let a_slot = [b.iadd(u32t, ly_bk, lx), b.iadd(u32t, ly_h_bk, lx)];
    let ly_tile = b.imul(u32t, ly, c_tile);
    let b_slot = [b.iadd(u32t, ly_tile, lx), b.iadd(u32t, ly_tile, lx_h)];
    b.branch(header);

    b.place_label(header);
    let kb = b.phi(u32t, &[(c0, entry), (kb_next, cont)]);
    let sums: [Id; 4] =
        std::array::from_fn(|i| b.phi(f32t, &[(zero_f, entry), (sum_next[i], cont)]));
    let more = b.ult(boolean, kb, k);
    b.loop_merge(after, cont);
    b.branch_conditional(more, loop_body, after);

    // body: A[32,16] と B[16,32] を 2 要素ずつ共有メモリへ。範囲外は index 0 を読んで 0 に置換。
    b.place_label(loop_body);
    let a_col = b.iadd(u32t, kb, lx);
    let a_col_ok = b.ult(boolean, a_col, k);
    for h in 0..2 {
        let ok = b.logical_and(boolean, row_ok[h], a_col_ok);
        let idx = b.iadd(u32t, row_k[h], a_col);
        let safe = b.select(u32t, ok, idx, c0);
        let p = b.access_chain(sb_f32_ptr, buf_a, &[c0, safe]);
        let raw = b.load(f32t, p);
        let v = b.select(f32t, ok, raw, zero_f);
        let sp = b.access_chain(tile_f32_ptr, tile_a, &[a_slot[h]]);
        b.store(sp, v);
    }
    let b_row = b.iadd(u32t, kb, ly);
    let b_row_ok = b.ult(boolean, b_row, k);
    let b_rn = b.imul(u32t, b_row, n);
    for h in 0..2 {
        let ok = b.logical_and(boolean, b_row_ok, col_ok[h]);
        let idx = b.iadd(u32t, b_rn, cols[h]);
        let safe = b.select(u32t, ok, idx, c0);
        let p = b.access_chain(sb_f32_ptr, buf_b, &[c0, safe]);
        let raw = b.load(f32t, p);
        let v = b.select(f32t, ok, raw, zero_f);
        let sp = b.access_chain(tile_f32_ptr, tile_b, &[b_slot[h]]);
        b.store(sp, v);
    }
    b.control_barrier(c_scope_wg, c_scope_wg, c_sem);

    // 内側 16 回を 2x2 アキュムレータへ完全展開（k 昇順）。
    let mut acc = sums;
    for j in 0..BK {
        let cj = b.const_u32(j);
        let cjt = b.const_u32(j * TILE);
        let a_off = [b.iadd(u32t, ly_bk, cj), b.iadd(u32t, ly_h_bk, cj)];
        let b_off = [b.iadd(u32t, cjt, lx), b.iadd(u32t, cjt, lx_h)];
        let av: [Id; 2] = std::array::from_fn(|h| {
            let p = b.access_chain(tile_f32_ptr, tile_a, &[a_off[h]]);
            b.load(f32t, p)
        });
        let bv: [Id; 2] = std::array::from_fn(|w| {
            let p = b.access_chain(tile_f32_ptr, tile_b, &[b_off[w]]);
            b.load(f32t, p)
        });
        for (h, &a_val) in av.iter().enumerate() {
            for (w, &b_val) in bv.iter().enumerate() {
                let i = h * 2 + w;
                let prod = b.fmul(f32t, a_val, b_val);
                if j + 1 == BK {
                    b.fadd_into(sum_next[i], f32t, acc[i], prod);
                    acc[i] = sum_next[i];
                } else {
                    acc[i] = b.fadd(f32t, acc[i], prod);
                }
            }
        }
    }
    b.control_barrier(c_scope_wg, c_scope_wg, c_sem);
    b.branch(cont);

    b.place_label(cont);
    b.iadd_into(kb_next, u32t, kb, c_bk);
    b.branch(header);

    // after: 範囲内の出力だけ書く（4 つそれぞれ条件分岐）。
    b.place_label(after);
    for h in 0..2 {
        for w in 0..2 {
            let store_l = b.new_label();
            let merge_l = b.new_label();
            let in_range = b.logical_and(boolean, row_ok[h], col_ok[w]);
            b.selection_merge(merge_l);
            b.branch_conditional(in_range, store_l, merge_l);
            b.place_label(store_l);
            let row_n = b.imul(u32t, rows[h], n);
            let c_idx = b.iadd(u32t, row_n, cols[w]);
            let c_p = b.access_chain(sb_f32_ptr, buf_c, &[c0, c_idx]);
            let mut value = sums[h * 2 + w];
            if let Some(bias) = buf_bias {
                // 列ごとに bias[col] を読み、max(sum + bias, 0)（NaN は 0）。
                let bp = b.access_chain(sb_f32_ptr, bias, &[c0, cols[w]]);
                let bv = b.load(f32t, bp);
                let biased = b.fadd(f32t, value, bv);
                let pos = b.ford_greater_than(boolean, biased, zero_f);
                value = b.select(f32t, pos, biased, zero_f);
            }
            b.store(c_p, value);
            b.branch(merge_l);
            b.place_label(merge_l);
        }
    }
    b.ret();
    b.end_function();

    b.entry_point(main, "main", &[wg_var, lid_var]);
    b.execution_mode_local_size(main, L, L, 1);
    b.finish()
}

/// 32x32 出力タイル版の行列積。契約（binding 0/1/2、push constant `{m,k,n}`、結果）は
/// [`matmul_f32`] と同じ。`LocalSize = 16, 16, 1`、各スレッドが 2x2 出力、`BK = 16`。
/// ディスパッチは `(ceil(n/32), ceil(m/32), 1)`。
pub fn matmul_f32_tile32() -> Vec<u32> {
    build_matmul32()
}

/// 融合カーネル `C[M,N] = relu(A[M,K] * B[K,N] + bias[N])`。32x32 タイル版と同じ構造。
///
/// - DescriptorSet 0: binding 0 = A、1 = B、2 = bias（長さ N）、3 = C。
/// - Push constant `{ uint m; uint k; uint n; }`、`LocalSize = 16, 16, 1`、
///   ディスパッチは `(ceil(n/32), ceil(m/32), 1)`。
/// - 範囲内の出力だけ `max(sum + bias[col], 0)` を書く（NaN は 0）。
pub fn matmul_bias_relu_f32() -> Vec<u32> {
    build_matmul32_impl(true)
}

/// 行優先 f32 の行列積 `C[M,N] = A[M,K] * B[K,N]`（16x16 タイル・1 出力/スレッドの基準実装）。
///
/// バックエンドは [`matmul_f32_tile32`] を使う（Arc A750 で同等以上、512³ で約 15% 高速）。
/// こちらは比較・回帰用の参照カーネルとして残している。
//////
/// - DescriptorSet 0: binding 0 = A、1 = B、2 = C（std430 の `float` 配列）。
/// - Push constant `{ uint m; uint k; uint n; }`（offset 0 / 4 / 8、size 12）。
/// - `LocalSize = 16, 16, 1`。`GlobalInvocationId.x` = 列、`.y` = 行。
///   ディスパッチは `(ceil(n/16), ceil(m/16), 1)`。
/// - `row < m && col < n` のときだけ `C[row*N + col] = Σ_k A[row*K + k] * B[k*N + col]`
///   を書く。16x16 の A/B タイルを Workgroup 共有メモリへ読み込み、
///   `OpControlBarrier` で同期しながら k 方向に 16 ずつ積和する（k 昇順）。
///   m/k/n が 16 の倍数でない端数は、共有メモリへ 0 を詰めて扱う。
pub fn matmul_f32() -> Vec<u32> {
    build_matmul()
}

/// `out[i] = a[i] + b[i]`（binding 0/1/2、push constant `{ uint count; }`）。
pub fn elementwise_add() -> Vec<u32> {
    build(Kind::Add)
}

/// `out[i] = a[i] * b[i]`（binding 0/1/2、push constant `{ uint count; }`）。
pub fn elementwise_mul() -> Vec<u32> {
    build(Kind::Mul)
}

/// `out[i] = a[i] > 0 ? a[i] : 0`（binding 0/2、push constant `{ uint count; }`）。
///
/// NaN は 0 になる（`f32::max(x, 0.0)` と同じ）。
pub fn relu() -> Vec<u32> {
    build(Kind::Relu)
}

/// `out[i] = a[i] * factor`（binding 0/2、push constant `{ uint count; float factor; }`、
/// offset 0 / 4）。
pub fn scale() -> Vec<u32> {
    build(Kind::Scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spirv::{encode_string, MAGIC, VERSION_1_3};
    use std::collections::HashSet;

    type Inst = (u32, Vec<u32>);

    fn all() -> [(&'static str, Vec<u32>); 4] {
        [
            ("add", elementwise_add()),
            ("mul", elementwise_mul()),
            ("relu", relu()),
            ("scale", scale()),
        ]
    }

    /// ヘッダ後の命令列を (opcode, operands) に分解する。語数の整合も検証する。
    fn parse(words: &[u32]) -> Vec<Inst> {
        let mut out = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let count = (words[i] >> 16) as usize;
            let opcode = words[i] & 0xFFFF;
            assert!(count >= 1, "zero word count");
            assert!(i + count <= words.len(), "instruction overruns module");
            out.push((opcode, words[i + 1..i + count].to_vec()));
            i += count;
        }
        assert_eq!(i, words.len(), "word counts must sum to module length");
        out
    }

    /// (結果型の有無, 結果 ID) を返す。結果を持たない命令は None。
    fn result_id(op: u32, operands: &[u32]) -> Option<u32> {
        match op {
            // 型・ラベル・関数などの結果型なし
            19..=23 | 28..=30 | 32 | 33 | 248 => Some(operands[0]),
            // 結果型 + 結果 ID
            43 | 54 | 59 | 61 | 65 | 128 | 129 | 132 | 133 | 136 | 167 | 169 | 176 | 186 | 245 => {
                Some(operands[1])
            }
            _ => None,
        }
    }

    fn decorations(insts: &[Inst], decoration: u32) -> Vec<(u32, u32)> {
        insts
            .iter()
            .filter(|(op, o)| *op == 71 && o[1] == decoration)
            .map(|(_, o)| (o[0], o[2]))
            .collect()
    }

    #[test]
    fn header_and_structure() {
        for (name, w) in all() {
            assert_eq!(w[0], MAGIC, "{name}");
            assert_eq!(w[1], VERSION_1_3, "{name}");
            assert_eq!(w[4], 0, "{name}: schema");
            let insts = parse(&w);
            let max = insts
                .iter()
                .filter_map(|(op, o)| result_id(*op, o))
                .max()
                .unwrap();
            assert!(w[3] > max, "{name}: bound");
            assert_eq!(w[3], max + 1, "{name}: bound is tight");
        }
    }

    #[test]
    fn entry_point_and_local_size() {
        for (name, w) in all() {
            let insts = parse(&w);
            let eps: Vec<_> = insts.iter().filter(|(op, _)| *op == 15).collect();
            assert_eq!(eps.len(), 1, "{name}");
            let o = &eps[0].1;
            assert_eq!(o[0], 5, "{name}: GLCompute");
            let expected = encode_string("main");
            assert_eq!(&o[2..2 + expected.len()], expected.as_slice(), "{name}");
            assert_eq!(
                o.len(),
                2 + expected.len() + 1,
                "{name}: interface is GlobalInvocationId only"
            );
            let modes: Vec<_> = insts.iter().filter(|(op, _)| *op == 16).collect();
            assert_eq!(modes.len(), 1, "{name}");
            assert_eq!(modes[0].1, vec![o[1], 17, 64, 1, 1], "{name}");
        }
    }

    #[test]
    fn descriptor_bindings_match_contract() {
        let bindings = |w: &[u32]| {
            let insts = parse(w);
            let sets = decorations(&insts, 34);
            let mut b = decorations(&insts, 33);
            assert!(sets.iter().all(|(_, s)| *s == 0));
            assert_eq!(sets.len(), b.len());
            b.sort_by_key(|&(_, n)| n);
            b.iter().map(|&(_, n)| n).collect::<Vec<_>>()
        };
        assert_eq!(bindings(&elementwise_add()), vec![0, 1, 2]);
        assert_eq!(bindings(&elementwise_mul()), vec![0, 1, 2]);
        assert_eq!(bindings(&relu()), vec![0, 2]);
        assert_eq!(bindings(&scale()), vec![0, 2]);
    }

    #[test]
    fn push_constant_layout() {
        let offsets = |w: &[u32]| -> Vec<(u32, u32)> {
            let mut v: Vec<(u32, u32)> = parse(w)
                .iter()
                .filter(|(op, o)| *op == 72 && o[2] == 35)
                .map(|(_, o)| (o[1], o[3]))
                .collect();
            v.sort_unstable();
            v
        };
        // storage buffer struct の member 0 offset 0 は共通。push constant 側を確認する。
        assert_eq!(offsets(&scale()), vec![(0, 0), (0, 0), (1, 4)]);
        assert_eq!(offsets(&relu()), vec![(0, 0), (0, 0)]);
        // push constant 変数が 1 つだけ存在する。
        for (name, w) in all() {
            let n = parse(&w)
                .iter()
                .filter(|(op, o)| *op == 59 && o[2] == 9)
                .count();
            assert_eq!(n, 1, "{name}");
        }
    }

    #[test]
    fn result_ids_are_unique() {
        for (name, w) in all() {
            let mut seen = HashSet::new();
            for (op, o) in parse(&w) {
                if let Some(id) = result_id(op, &o) {
                    assert!(id != 0, "{name}");
                    assert!(seen.insert(id), "{name}: duplicate id {id}");
                }
            }
        }
    }

    #[test]
    fn only_contract_opcodes_are_emitted() {
        let allowed: HashSet<u32> = [
            14, 15, 16, 17, 19, 20, 21, 22, 23, 29, 30, 32, 33, 43, 54, 56, 59, 61, 62, 65, 71, 72,
            129, 133, 169, 176, 186, 247, 248, 249, 250, 253,
        ]
        .into();
        for (name, w) in all() {
            for (op, _) in parse(&w) {
                assert!(allowed.contains(&op), "{name}: unexpected opcode {op}");
            }
        }
    }

    #[test]
    fn output_is_deterministic() {
        assert_eq!(elementwise_add(), elementwise_add());
        assert_eq!(elementwise_mul(), elementwise_mul());
        assert_eq!(relu(), relu());
        assert_eq!(scale(), scale());
        assert_ne!(elementwise_add(), elementwise_mul());
    }

    #[test]
    fn matmul_structure_matches_contract() {
        let w = matmul_f32();
        assert_eq!(w[0], MAGIC);
        assert_eq!(w[1], VERSION_1_3);
        let insts = parse(&w);

        // bound が緊密で、結果 ID が重複しない。
        let mut seen = HashSet::new();
        for (op, o) in &insts {
            if let Some(id) = result_id(*op, o) {
                assert!(id != 0 && seen.insert(id), "duplicate id {id}");
            }
        }
        assert_eq!(w[3], seen.iter().max().unwrap() + 1);

        // エントリポイントと LocalSize。
        let eps: Vec<_> = insts.iter().filter(|(op, _)| *op == 15).collect();
        assert_eq!(eps.len(), 1);
        assert_eq!(eps[0].1[0], 5);
        let modes: Vec<_> = insts.iter().filter(|(op, _)| *op == 16).collect();
        assert_eq!(modes.len(), 1);
        assert_eq!(
            modes[0].1,
            vec![eps[0].1[1], 17, MATMUL_LOCAL_X, MATMUL_LOCAL_Y, 1]
        );
        assert_eq!((MATMUL_LOCAL_X, MATMUL_LOCAL_Y), (16, 16));

        // binding 0/1/2、set 0。
        let sets = decorations(&insts, 34);
        let mut binds = decorations(&insts, 33);
        assert!(sets.iter().all(|(_, s)| *s == 0));
        assert_eq!(sets.len(), 3);
        binds.sort_by_key(|&(_, n)| n);
        assert_eq!(
            binds.iter().map(|&(_, n)| n).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );

        // push constant: member 0/1/2 が offset 0/4/8。
        let mut offs: Vec<(u32, u32)> = insts
            .iter()
            .filter(|(op, o)| *op == 72 && o[2] == 35)
            .map(|(_, o)| (o[1], o[3]))
            .collect();
        offs.sort_unstable();
        assert_eq!(offs, vec![(0, 0), (0, 0), (1, 4), (2, 8)]);
        let pcs = insts
            .iter()
            .filter(|(op, o)| *op == 59 && o[2] == 9)
            .count();
        assert_eq!(pcs, 1);

        // ループ構造: OpLoopMerge 1 つ、OpPhi 2 つ（i と sum）。
        assert_eq!(insts.iter().filter(|(op, _)| *op == 246).count(), 1);
        assert_eq!(insts.iter().filter(|(op, _)| *op == 245).count(), 2);

        // 許可された opcode のみ。
        let allowed: HashSet<u32> = [
            14, 15, 16, 17, 19, 20, 21, 22, 23, 28, 29, 30, 32, 33, 43, 54, 56, 59, 61, 62, 65, 71,
            72, 128, 129, 132, 133, 167, 169, 176, 224, 245, 246, 247, 248, 249, 250, 253,
        ]
        .into();
        for (op, _) in &insts {
            assert!(allowed.contains(op), "unexpected opcode {op}");
        }
    }

    #[test]
    fn matmul32_structure() {
        let w = matmul_f32_tile32();
        assert_eq!(w[0], MAGIC);
        let insts = parse(&w);
        let mut seen = HashSet::new();
        for (op, o) in &insts {
            if let Some(id) = result_id(*op, o) {
                assert!(id != 0 && seen.insert(id), "duplicate id {id}");
            }
        }
        assert_eq!(w[3], seen.iter().max().unwrap() + 1);
        let modes: Vec<_> = insts.iter().filter(|(op, _)| *op == 16).collect();
        assert_eq!(modes.len(), 1);
        assert_eq!(modes[0].1[1..], [17, MATMUL32_LOCAL, MATMUL32_LOCAL, 1]);
        let mut binds = decorations(&insts, 33);
        binds.sort_by_key(|&(_, n)| n);
        assert_eq!(
            binds.iter().map(|&(_, n)| n).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        // ループ 1 つ、Phi は kb + 4 アキュムレータ、バリア 2 つ。
        assert_eq!(insts.iter().filter(|(op, _)| *op == 246).count(), 1);
        assert_eq!(insts.iter().filter(|(op, _)| *op == 245).count(), 5);
        assert_eq!(insts.iter().filter(|(op, _)| *op == 224).count(), 2);
        assert_eq!(matmul_f32_tile32(), matmul_f32_tile32());
    }

    #[test]
    fn matmul_bias_relu_structure() {
        let w = matmul_bias_relu_f32();
        assert_eq!(w[0], MAGIC);
        let insts = parse(&w);
        let mut seen = HashSet::new();
        for (op, o) in &insts {
            if let Some(id) = result_id(*op, o) {
                assert!(id != 0 && seen.insert(id), "duplicate id {id}");
            }
        }
        assert_eq!(w[3], seen.iter().max().unwrap() + 1);
        let modes: Vec<_> = insts.iter().filter(|(op, _)| *op == 16).collect();
        assert_eq!(modes.len(), 1);
        assert_eq!(modes[0].1[1..], [17, MATMUL32_LOCAL, MATMUL32_LOCAL, 1]);
        let sets = decorations(&insts, 34);
        let mut binds = decorations(&insts, 33);
        assert!(sets.iter().all(|(_, s)| *s == 0));
        assert_eq!(sets.len(), 4);
        binds.sort_by_key(|&(_, n)| n);
        assert_eq!(
            binds.iter().map(|&(_, n)| n).collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );
        let mut offs: Vec<(u32, u32)> = insts
            .iter()
            .filter(|(op, o)| *op == 72 && o[2] == 35)
            .map(|(_, o)| (o[1], o[3]))
            .collect();
        offs.sort_unstable();
        assert_eq!(offs, vec![(0, 0), (0, 0), (1, 4), (2, 8)]);
        assert_eq!(
            insts
                .iter()
                .filter(|(op, o)| *op == 59 && o[2] == 9)
                .count(),
            1
        );
        assert_eq!(insts.iter().filter(|(op, _)| *op == 246).count(), 1);
        assert_eq!(insts.iter().filter(|(op, _)| *op == 245).count(), 5);
        assert_eq!(insts.iter().filter(|(op, _)| *op == 224).count(), 2);
        let allowed: HashSet<u32> = [
            14, 15, 16, 17, 19, 20, 21, 22, 23, 28, 29, 30, 32, 33, 43, 54, 56, 59, 61, 62, 65, 71,
            72, 128, 129, 132, 133, 167, 169, 176, 186, 224, 245, 246, 247, 248, 249, 250, 253,
        ]
        .into();
        for (op, _) in &insts {
            assert!(allowed.contains(op), "unexpected opcode {op}");
        }
        assert_eq!(matmul_bias_relu_f32(), matmul_bias_relu_f32());
        assert_ne!(matmul_bias_relu_f32(), matmul_f32_tile32());
    }

    #[test]
    fn matmul_is_deterministic() {
        assert_eq!(matmul_f32(), matmul_f32());
        assert_ne!(matmul_f32(), elementwise_add());
    }
}
