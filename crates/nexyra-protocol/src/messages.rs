//! メッセージごとのペイロード符号化。
//!
//! フレームのペイロードに載せる最小限のメッセージを定義する。
//! すべてリトルエンディアンで、文字列は長さ（u32）+ UTF-8。

use nexyra_core::{Error, Result};
use nexyra_mesh::{Capabilities, GpuInfo, NodeInfo, MAX_GPUS};

use crate::{
    get_string, get_u16, get_u32, get_u64, put_string, put_u16, put_u32, put_u64, VERSION,
};

/// Hello に載せられる機能名の最大数。
pub const MAX_FEATURES: usize = 64;
/// 機能名 1 つの最大バイト数。
pub const MAX_FEATURE_LEN: usize = 64;

fn invalid(message: impl Into<String>) -> Error {
    Error::invalid_argument(format!("protocol: {}", message.into()))
}

/// 接続開始時のあいさつ。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hello {
    /// 相手のプロトコルバージョン。
    pub version: u8,
    /// 対応機能の名前。
    pub features: Vec<String>,
}

/// Hello のペイロードを作る。
pub fn encode_hello(features: &[&str]) -> Result<Vec<u8>> {
    if features.len() > MAX_FEATURES {
        return Err(invalid("too many hello features"));
    }
    let mut out = vec![VERSION];
    put_u32(&mut out, features.len() as u32);
    for feature in features {
        if feature.is_empty() || feature.len() > MAX_FEATURE_LEN {
            return Err(invalid("hello feature must be 1..=64 bytes"));
        }
        put_string(&mut out, feature)?;
    }
    Ok(out)
}

/// Hello のペイロードを読む。知らないバージョンもそのまま返す。
pub fn decode_hello(bytes: &[u8]) -> Result<Hello> {
    let mut pos = 0;
    let version = *bytes.first().ok_or_else(|| invalid("empty hello"))?;
    pos += 1;
    let count = get_u32(bytes, &mut pos)? as usize;
    if count > MAX_FEATURES {
        return Err(invalid("too many hello features"));
    }
    let mut features = Vec::with_capacity(count);
    for _ in 0..count {
        let feature = get_string(bytes, &mut pos)?;
        if feature.is_empty() || feature.len() > MAX_FEATURE_LEN {
            return Err(invalid("hello feature must be 1..=64 bytes"));
        }
        features.push(feature);
    }
    if pos != bytes.len() {
        return Err(invalid("trailing bytes in hello"));
    }
    Ok(Hello { version, features })
}

/// ノード情報のペイロードを作る。
pub fn encode_node_info(info: &NodeInfo) -> Result<Vec<u8>> {
    info.validate()?;
    let mut out = Vec::new();
    put_u64(&mut out, info.id);
    put_string(&mut out, &info.addr)?;
    put_u16(&mut out, info.capabilities.cpu_cores);
    put_u64(&mut out, info.capabilities.memory_bytes);
    match &info.capabilities.gpu {
        Some(gpu) => {
            out.push(1);
            put_string(&mut out, gpu)?;
        }
        None => out.push(0),
    }
    put_u64(&mut out, info.last_seen_ms);
    put_u16(&mut out, info.capabilities.gpus.len() as u16);
    for gpu in &info.capabilities.gpus {
        put_u64(&mut out, gpu.id);
        put_string(&mut out, &gpu.name)?;
        put_u64(&mut out, gpu.memory_bytes);
    }
    Ok(out)
}

/// ノード情報のペイロードを読む。
pub fn decode_node_info(bytes: &[u8]) -> Result<NodeInfo> {
    let mut pos = 0;
    let id = get_u64(bytes, &mut pos)?;
    let addr = get_string(bytes, &mut pos)?;
    let cpu_cores = get_u16(bytes, &mut pos)?;
    let memory_bytes = get_u64(bytes, &mut pos)?;
    let gpu_flag = *bytes
        .get(pos)
        .ok_or_else(|| invalid("truncated node info"))?;
    pos += 1;
    let gpu = match gpu_flag {
        0 => None,
        1 => Some(get_string(bytes, &mut pos)?),
        _ => return Err(invalid("invalid gpu flag")),
    };
    let last_seen_ms = get_u64(bytes, &mut pos)?;
    // v2 以降は GPU 一覧が続く。v1 のペイロードはここで終わる。
    let mut gpus = Vec::new();
    if pos < bytes.len() {
        let count = get_u16(bytes, &mut pos)? as usize;
        if count > MAX_GPUS {
            return Err(invalid(format!("too many gpus (max {MAX_GPUS})")));
        }
        gpus.reserve(count);
        for _ in 0..count {
            let id = get_u64(bytes, &mut pos)?;
            let name = get_string(bytes, &mut pos)?;
            let memory_bytes = get_u64(bytes, &mut pos)?;
            gpus.push(GpuInfo {
                id,
                name,
                memory_bytes,
            });
        }
    }
    if pos != bytes.len() {
        return Err(invalid("trailing bytes in node info"));
    }
    let info = NodeInfo {
        id,
        addr,
        capabilities: Capabilities {
            cpu_cores,
            memory_bytes,
            gpu,
            gpus,
        },
        last_seen_ms,
    };
    info.validate()?;
    Ok(info)
}

/// ハートビートのペイロードを作る。
pub fn encode_heartbeat(node_id: u64, sent_ms: u64) -> Result<Vec<u8>> {
    if node_id == 0 {
        return Err(invalid("heartbeat node id 0 is reserved"));
    }
    let mut out = Vec::new();
    put_u64(&mut out, node_id);
    put_u64(&mut out, sent_ms);
    Ok(out)
}

/// ハートビートのペイロードを読む。
pub fn decode_heartbeat(bytes: &[u8]) -> Result<(u64, u64)> {
    let mut pos = 0;
    let node_id = get_u64(bytes, &mut pos)?;
    let sent_ms = get_u64(bytes, &mut pos)?;
    if pos != bytes.len() {
        return Err(invalid("trailing bytes in heartbeat"));
    }
    if node_id == 0 {
        return Err(invalid("heartbeat node id 0 is reserved"));
    }
    Ok((node_id, sent_ms))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node() -> NodeInfo {
        NodeInfo {
            id: 7,
            addr: "10.0.0.7:9000".into(),
            capabilities: Capabilities {
                cpu_cores: 16,
                memory_bytes: 32 << 30,
                gpu: Some("Arc A750".into()),
                gpus: vec![
                    GpuInfo {
                        id: 1,
                        name: "Arc A750".into(),
                        memory_bytes: 8 << 30,
                    },
                    GpuInfo {
                        id: 2,
                        name: "Arc A380".into(),
                        memory_bytes: 6 << 30,
                    },
                ],
            },
            last_seen_ms: 1234,
        }
    }

    #[test]
    fn hello_roundtrip_and_limits() {
        let bytes = encode_hello(&["frames", "tensor-chunk"]).unwrap();
        let hello = decode_hello(&bytes).unwrap();
        assert_eq!(hello.version, VERSION);
        assert_eq!(hello.features, vec!["frames", "tensor-chunk"]);

        assert!(encode_hello(&vec!["x"; MAX_FEATURES + 1]).is_err());
        assert!(encode_hello(&[""]).is_err());
        assert!(decode_hello(&[]).is_err());
        let mut bad = bytes.clone();
        bad.push(0);
        assert!(decode_hello(&bad).is_err());
    }

    #[test]
    fn node_info_roundtrip() {
        let info = node();
        let bytes = encode_node_info(&info).unwrap();
        assert_eq!(decode_node_info(&bytes).unwrap(), info);

        let mut no_gpu = info.clone();
        no_gpu.capabilities.gpu = None;
        no_gpu.capabilities.gpus.clear();
        let bytes = encode_node_info(&no_gpu).unwrap();
        assert_eq!(decode_node_info(&bytes).unwrap(), no_gpu);

        let mut bad = bytes.clone();
        bad.pop();
        assert!(decode_node_info(&bad).is_err());

        let mut invalid = info.clone();
        invalid.capabilities.gpus[0].memory_bytes = 0;
        assert!(encode_node_info(&invalid).is_err());
    }

    #[test]
    fn node_info_reads_a_v1_payload_without_gpus() {
        let mut info = node();
        info.capabilities.gpus.clear();
        let mut bytes = encode_node_info(&info).unwrap();
        // v1 は last_seen_ms で終わる。v2 の GPU 数（u16 = 0）を削る。
        bytes.truncate(bytes.len() - 2);
        let decoded = decode_node_info(&bytes).unwrap();
        assert!(decoded.capabilities.gpus.is_empty());
        assert_eq!(decoded.capabilities.gpu, info.capabilities.gpu);
    }

    #[test]
    fn heartbeat_roundtrip_and_validation() {
        let bytes = encode_heartbeat(3, 99).unwrap();
        assert_eq!(decode_heartbeat(&bytes).unwrap(), (3, 99));
        assert!(encode_heartbeat(0, 1).is_err());
        assert!(decode_heartbeat(&bytes[..7]).is_err());
        assert!(decode_heartbeat(&[0; 16]).is_err());
    }
}
