//! 最小の SPIR-V モジュールビルダー。
//!
//! 環境にシェーダコンパイラが無くても要素加算カーネルを用意できるよう、
//! SPIR-V 1.0 のバイナリを直接組み立てる。生成するのは次の GLSL 相当:
//!
//! ```glsl
//! layout(local_size_x = 64) in;
//! layout(set = 0, binding = 0) buffer A { float a[]; };
//! layout(set = 0, binding = 1) buffer B { float b[]; };
//! layout(set = 0, binding = 2) buffer O { float o[]; };
//! layout(push_constant) uniform P { uint count; };
//! void main() {
//!     uint i = gl_GlobalInvocationID.x;
//!     if (i < count) { o[i] = a[i] + b[i]; }
//! }
//! ```
//!
//! SPIR-V 1.0 で動かすため、storage buffer は `Uniform` ストレージクラス +
//! `BufferBlock` 装飾で表現する（拡張なしで全ドライバが受け付ける形）。

/// SPIR-V のマジックナンバー。
pub const MAGIC: u32 = 0x0723_0203;
/// ワークグループの X サイズ。
pub const LOCAL_SIZE_X: u32 = 64;

// オペコード。
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_F_ADD: u16 = 129;
const OP_U_LESS_THAN: u16 = 176;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;

// 列挙値。
const CAPABILITY_SHADER: u32 = 1;
const ADDRESSING_LOGICAL: u32 = 0;
const MEMORY_GLSL450: u32 = 1;
const EXEC_MODEL_GLCOMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const STORAGE_INPUT: u32 = 1;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_PUSH_CONSTANT: u32 = 9;
const DECORATION_BLOCK: u32 = 2;
const DECORATION_BUFFER_BLOCK: u32 = 3;
const DECORATION_ARRAY_STRIDE: u32 = 6;
const DECORATION_BUILTIN: u32 = 11;
const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;
const DECORATION_OFFSET: u32 = 35;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;

/// 命令 1 つ分（ワード数 + オペコード、オペランド）を `out` に追加する。
fn inst(out: &mut Vec<u32>, op: u16, operands: &[u32]) {
    let words = u32::try_from(operands.len() + 1).expect("operand count fits in u32");
    out.push((words << 16) | u32::from(op));
    out.extend_from_slice(operands);
}

/// NUL 終端・4 バイト詰めの文字列リテラルをワード列にする。
fn string_words(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// `out[i] = a[i] + b[i]`（`i < count`）を計算する compute シェーダを生成する。
///
/// バインディングは set 0 の 0=a、1=b、2=out（いずれも float 配列）、
/// push constant はオフセット 0 の `u32 count`。エントリポイント名は `main`。
pub fn build_add_f32() -> Vec<u32> {
    // ID 割り当て（1 始まり）。
    let mut next = 0u32;
    let mut new_id = || {
        next += 1;
        next
    };
    let t_void = new_id();
    let t_fn = new_id();
    let t_uint = new_id();
    let t_float = new_id();
    let t_bool = new_id();
    let t_v3 = new_id();
    let t_rtarr = new_id();
    let t_buf = new_id();
    let t_pc = new_id();
    let t_p_buf = new_id();
    let t_p_pc = new_id();
    let t_p_in_v3 = new_id();
    let t_p_float = new_id();
    let t_p_pc_uint = new_id();
    let v_gid = new_id();
    let v_a = new_id();
    let v_b = new_id();
    let v_o = new_id();
    let v_pc = new_id();
    let c0 = new_id();
    let f_main = new_id();
    let l_entry = new_id();
    let l_body = new_id();
    let l_merge = new_id();
    let r_gid = new_id();
    let r_i = new_id();
    let r_cp = new_id();
    let r_count = new_id();
    let r_cond = new_id();
    let r_pa = new_id();
    let r_pb = new_id();
    let r_po = new_id();
    let r_va = new_id();
    let r_vb = new_id();
    let r_sum = new_id();
    let bound = next + 1;

    let mut head = Vec::new();
    inst(&mut head, OP_CAPABILITY, &[CAPABILITY_SHADER]);
    inst(
        &mut head,
        OP_MEMORY_MODEL,
        &[ADDRESSING_LOGICAL, MEMORY_GLSL450],
    );

    let mut entry = vec![EXEC_MODEL_GLCOMPUTE, f_main];
    entry.extend(string_words("main"));
    entry.push(v_gid);
    inst(&mut head, OP_ENTRY_POINT, &entry);
    inst(
        &mut head,
        OP_EXECUTION_MODE,
        &[f_main, EXEC_MODE_LOCAL_SIZE, LOCAL_SIZE_X, 1, 1],
    );

    // 装飾。
    inst(
        &mut head,
        OP_DECORATE,
        &[v_gid, DECORATION_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID],
    );
    inst(
        &mut head,
        OP_DECORATE,
        &[t_rtarr, DECORATION_ARRAY_STRIDE, 4],
    );
    inst(&mut head, OP_DECORATE, &[t_buf, DECORATION_BUFFER_BLOCK]);
    inst(
        &mut head,
        OP_MEMBER_DECORATE,
        &[t_buf, 0, DECORATION_OFFSET, 0],
    );
    inst(&mut head, OP_DECORATE, &[t_pc, DECORATION_BLOCK]);
    inst(
        &mut head,
        OP_MEMBER_DECORATE,
        &[t_pc, 0, DECORATION_OFFSET, 0],
    );
    for (var, binding) in [(v_a, 0), (v_b, 1), (v_o, 2)] {
        inst(&mut head, OP_DECORATE, &[var, DECORATION_DESCRIPTOR_SET, 0]);
        inst(&mut head, OP_DECORATE, &[var, DECORATION_BINDING, binding]);
    }

    // 型・定数・グローバル変数。
    inst(&mut head, OP_TYPE_VOID, &[t_void]);
    inst(&mut head, OP_TYPE_FUNCTION, &[t_fn, t_void]);
    inst(&mut head, OP_TYPE_INT, &[t_uint, 32, 0]);
    inst(&mut head, OP_TYPE_FLOAT, &[t_float, 32]);
    inst(&mut head, OP_TYPE_BOOL, &[t_bool]);
    inst(&mut head, OP_TYPE_VECTOR, &[t_v3, t_uint, 3]);
    inst(&mut head, OP_TYPE_RUNTIME_ARRAY, &[t_rtarr, t_float]);
    inst(&mut head, OP_TYPE_STRUCT, &[t_buf, t_rtarr]);
    inst(&mut head, OP_TYPE_STRUCT, &[t_pc, t_uint]);
    inst(
        &mut head,
        OP_TYPE_POINTER,
        &[t_p_buf, STORAGE_UNIFORM, t_buf],
    );
    inst(
        &mut head,
        OP_TYPE_POINTER,
        &[t_p_pc, STORAGE_PUSH_CONSTANT, t_pc],
    );
    inst(
        &mut head,
        OP_TYPE_POINTER,
        &[t_p_in_v3, STORAGE_INPUT, t_v3],
    );
    inst(
        &mut head,
        OP_TYPE_POINTER,
        &[t_p_float, STORAGE_UNIFORM, t_float],
    );
    inst(
        &mut head,
        OP_TYPE_POINTER,
        &[t_p_pc_uint, STORAGE_PUSH_CONSTANT, t_uint],
    );
    inst(&mut head, OP_VARIABLE, &[t_p_in_v3, v_gid, STORAGE_INPUT]);
    for var in [v_a, v_b, v_o] {
        inst(&mut head, OP_VARIABLE, &[t_p_buf, var, STORAGE_UNIFORM]);
    }
    inst(
        &mut head,
        OP_VARIABLE,
        &[t_p_pc, v_pc, STORAGE_PUSH_CONSTANT],
    );
    inst(&mut head, OP_CONSTANT, &[t_uint, c0, 0]);

    // main 関数。
    inst(&mut head, OP_FUNCTION, &[t_void, f_main, 0, t_fn]);
    inst(&mut head, OP_LABEL, &[l_entry]);
    inst(&mut head, OP_LOAD, &[t_v3, r_gid, v_gid]);
    inst(&mut head, OP_COMPOSITE_EXTRACT, &[t_uint, r_i, r_gid, 0]);
    inst(&mut head, OP_ACCESS_CHAIN, &[t_p_pc_uint, r_cp, v_pc, c0]);
    inst(&mut head, OP_LOAD, &[t_uint, r_count, r_cp]);
    inst(&mut head, OP_U_LESS_THAN, &[t_bool, r_cond, r_i, r_count]);
    inst(&mut head, OP_SELECTION_MERGE, &[l_merge, 0]);
    inst(&mut head, OP_BRANCH_CONDITIONAL, &[r_cond, l_body, l_merge]);
    inst(&mut head, OP_LABEL, &[l_body]);
    inst(&mut head, OP_ACCESS_CHAIN, &[t_p_float, r_pa, v_a, c0, r_i]);
    inst(&mut head, OP_ACCESS_CHAIN, &[t_p_float, r_pb, v_b, c0, r_i]);
    inst(&mut head, OP_ACCESS_CHAIN, &[t_p_float, r_po, v_o, c0, r_i]);
    inst(&mut head, OP_LOAD, &[t_float, r_va, r_pa]);
    inst(&mut head, OP_LOAD, &[t_float, r_vb, r_pb]);
    inst(&mut head, OP_F_ADD, &[t_float, r_sum, r_va, r_vb]);
    inst(&mut head, OP_STORE, &[r_po, r_sum]);
    inst(&mut head, OP_BRANCH, &[l_merge]);
    inst(&mut head, OP_LABEL, &[l_merge]);
    inst(&mut head, OP_RETURN, &[]);
    inst(&mut head, OP_FUNCTION_END, &[]);

    // ヘッダ: magic, version 1.0, generator, bound, schema。
    let mut module = vec![MAGIC, 0x0001_0000, 0, bound, 0];
    module.extend(head);
    module
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 命令列を (opcode, operands) に分解する。ワード数が不整合なら panic。
    fn decode(module: &[u32]) -> Vec<(u16, Vec<u32>)> {
        let mut out = Vec::new();
        let mut pos = 5;
        while pos < module.len() {
            let w = module[pos];
            let count = (w >> 16) as usize;
            assert!(count >= 1, "zero-length instruction at {pos}");
            assert!(pos + count <= module.len(), "instruction overruns module");
            out.push(((w & 0xffff) as u16, module[pos + 1..pos + count].to_vec()));
            pos += count;
        }
        assert_eq!(pos, module.len());
        out
    }

    #[test]
    fn header_is_valid() {
        let m = build_add_f32();
        assert_eq!(m[0], MAGIC);
        assert_eq!(m[1], 0x0001_0000);
        assert_eq!(m[4], 0);
        assert!(m[3] > 1);
    }

    #[test]
    fn ids_are_below_bound_and_defined_once() {
        let m = build_add_f32();
        let bound = m[3];
        let insts = decode(&m);
        // 結果 ID を持つ命令（オペランド位置は命令ごとに異なる）。
        let mut defined = Vec::new();
        for (op, ops) in &insts {
            let result = match *op {
                OP_TYPE_VOID
                | OP_TYPE_BOOL
                | OP_TYPE_INT
                | OP_TYPE_FLOAT
                | OP_TYPE_VECTOR
                | OP_TYPE_RUNTIME_ARRAY
                | OP_TYPE_STRUCT
                | OP_TYPE_POINTER
                | OP_TYPE_FUNCTION
                | OP_LABEL => Some(ops[0]),
                OP_CONSTANT | OP_FUNCTION | OP_VARIABLE | OP_LOAD | OP_ACCESS_CHAIN
                | OP_COMPOSITE_EXTRACT | OP_F_ADD | OP_U_LESS_THAN => Some(ops[1]),
                _ => None,
            };
            if let Some(id) = result {
                assert!(id > 0 && id < bound, "id {id} out of bound {bound}");
                assert!(!defined.contains(&id), "id {id} defined twice");
                defined.push(id);
            }
        }
        assert_eq!(
            defined.len() as u32,
            bound - 1,
            "every id is used as a result"
        );
    }

    #[test]
    fn structure_matches_spec() {
        let insts = decode(&build_add_f32());
        assert_eq!(insts[0], (OP_CAPABILITY, vec![CAPABILITY_SHADER]));
        assert_eq!(insts[1].0, OP_MEMORY_MODEL);
        let (op, ops) = &insts[2];
        assert_eq!(*op, OP_ENTRY_POINT);
        assert_eq!(ops[0], EXEC_MODEL_GLCOMPUTE);
        assert_eq!(ops[2], u32::from_le_bytes(*b"main"));
        assert_eq!(ops[3], 0, "name is NUL-terminated in its own word");
        let (op, ops) = &insts[3];
        assert_eq!(*op, OP_EXECUTION_MODE);
        assert_eq!(&ops[1..], &[EXEC_MODE_LOCAL_SIZE, 64, 1, 1]);
        // 3 つのバインディングが set 0 / binding 0,1,2 で装飾されている。
        let bindings: Vec<u32> = insts
            .iter()
            .filter(|(op, ops)| *op == OP_DECORATE && ops[1] == DECORATION_BINDING)
            .map(|(_, ops)| ops[2])
            .collect();
        assert_eq!(bindings, vec![0, 1, 2]);
        let sets = insts
            .iter()
            .filter(|(op, ops)| {
                *op == OP_DECORATE && ops[1] == DECORATION_DESCRIPTOR_SET && ops[2] == 0
            })
            .count();
        assert_eq!(sets, 3);
        // 関数は FunctionEnd で閉じ、直前は Return。
        let n = insts.len();
        assert_eq!(insts[n - 1].0, OP_FUNCTION_END);
        assert_eq!(insts[n - 2].0, OP_RETURN);
        assert_eq!(insts.iter().filter(|(op, _)| *op == OP_F_ADD).count(), 1);
    }

    #[test]
    fn string_words_pads_and_terminates() {
        assert_eq!(string_words("main"), vec![u32::from_le_bytes(*b"main"), 0]);
        assert_eq!(
            string_words("ab"),
            vec![u32::from_le_bytes([b'a', b'b', 0, 0])]
        );
    }
}
