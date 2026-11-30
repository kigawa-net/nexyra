//! # nexyra-storage
//!
//! ローカル・分散ストレージの抽象。
//!
//! キー・バリュー形式の [`Store`] トレイトと、ローカルディスク実装の
//! [`LocalStore`] を提供する。外部クレートには依存しない。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::fs;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use nexyra_core::{Error, Result};

/// クレート名。
pub const CRATE_NAME: &str = "nexyra-storage";

/// 一時ファイル名の接頭辞。この接頭辞で始まる要素を含むキーは使えない。
const TMP_PREFIX: &str = ".tmp-";

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// バイト列を key で保存・取得するストレージの抽象。
///
/// key は `/` 区切りの相対パス形式の文字列。
pub trait Store {
    /// `key` に `bytes` を保存する。既存の値は置き換える。
    fn put(&self, key: &str, bytes: &[u8]) -> Result<()>;
    /// `key` の値を返す。存在しなければ `Ok(None)`。
    fn get(&self, key: &str) -> Result<Option<Vec<u8>>>;
    /// `key` を削除する。存在して削除したら `true`、無ければ `false`。
    fn remove(&self, key: &str) -> Result<bool>;
    /// `prefix` で始まる key を昇順で返す。
    fn list(&self, prefix: &str) -> Result<Vec<String>>;
}

/// ローカルディスク上のストレージ。`root` 配下に key のとおりにファイルを置く。
///
/// 書き込みは同一ディレクトリの一時ファイルへ書いてから `rename` する
/// ため、読み手は古い内容か新しい内容のどちらかだけを見る。
#[derive(Debug, Clone)]
pub struct LocalStore {
    root: PathBuf,
}

impl LocalStore {
    /// `root` を根にするストアを作る。ディレクトリは書き込み時に作られる。
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// ストアの根ディレクトリ。
    pub fn root(&self) -> &Path {
        &self.root
    }

    fn path_for(&self, key: &str) -> Result<PathBuf> {
        validate_key(key)?;
        Ok(key.split('/').fold(self.root.clone(), |p, s| p.join(s)))
    }
}

fn bad(key: &str, why: &str) -> Error {
    Error::invalid_argument(format!("invalid storage key {key:?}: {why}"))
}

/// 要素列の共通検査。
fn check_segments(key: &str, segments: &[&str]) -> Result<()> {
    if key.contains('\\') {
        return Err(bad(key, "backslash is not allowed"));
    }
    if key.contains('\0') {
        return Err(bad(key, "NUL is not allowed"));
    }
    for s in segments {
        match *s {
            "" => return Err(bad(key, "empty path segment")),
            "." | ".." => return Err(bad(key, "'.' and '..' are not allowed")),
            s if s.starts_with(TMP_PREFIX) => {
                return Err(bad(key, "segment starts with reserved '.tmp-'"))
            }
            _ => {}
        }
    }
    Ok(())
}

fn validate_key(key: &str) -> Result<()> {
    if key.is_empty() {
        return Err(bad(key, "empty key"));
    }
    if key.starts_with('/') {
        return Err(bad(key, "absolute path"));
    }
    // Windows のドライブレター等 (`C:`) も絶対パス扱いで拒否する。
    if key.split('/').any(|s| s.contains(':')) {
        return Err(bad(key, "':' is not allowed"));
    }
    check_segments(key, &key.split('/').collect::<Vec<_>>())
}

fn validate_prefix(prefix: &str) -> Result<()> {
    if prefix.is_empty() {
        return Ok(());
    }
    if prefix.starts_with('/') {
        return Err(bad(prefix, "absolute path"));
    }
    if prefix.contains(':') {
        return Err(bad(prefix, "':' is not allowed"));
    }
    // 末尾の部分一致要素は空でもよい（`dir/`）。
    let body = prefix.strip_suffix('/').unwrap_or(prefix);
    check_segments(prefix, &body.split('/').collect::<Vec<_>>())
}

fn io_err(what: &str, path: &Path, e: &std::io::Error) -> Error {
    Error::io(format!("{what} {}: {e}", path.display()))
}

fn is_absent(kind: ErrorKind) -> bool {
    matches!(kind, ErrorKind::NotFound | ErrorKind::NotADirectory)
}

fn write_tmp(tmp: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(tmp)?;
    f.write_all(bytes)?;
    f.sync_all()
}

impl Store for LocalStore {
    fn put(&self, key: &str, bytes: &[u8]) -> Result<()> {
        let path = self.path_for(key)?;
        let dir = path
            .parent()
            .ok_or_else(|| bad(key, "no parent directory"))?;
        fs::create_dir_all(dir).map_err(|e| io_err("create_dir_all", dir, &e))?;
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!("{TMP_PREFIX}{}-{seq}", std::process::id()));
        let result = write_tmp(&tmp, bytes).and_then(|()| fs::rename(&tmp, &path));
        if let Err(e) = result {
            let _ = fs::remove_file(&tmp);
            return Err(io_err("write", &path, &e));
        }
        Ok(())
    }

    fn get(&self, key: &str) -> Result<Option<Vec<u8>>> {
        let path = self.path_for(key)?;
        match fs::read(&path) {
            Ok(b) => Ok(Some(b)),
            Err(e) if is_absent(e.kind()) => Ok(None),
            Err(e) => Err(io_err("read", &path, &e)),
        }
    }

    fn remove(&self, key: &str) -> Result<bool> {
        let path = self.path_for(key)?;
        match fs::remove_file(&path) {
            Ok(()) => Ok(true),
            Err(e) if is_absent(e.kind()) => Ok(false),
            Err(e) => Err(io_err("remove", &path, &e)),
        }
    }

    fn list(&self, prefix: &str) -> Result<Vec<String>> {
        validate_prefix(prefix)?;
        // prefix の最後の `/` までのディレクトリから辿り始める。
        let start_rel = prefix.rfind('/').map_or("", |i| &prefix[..i]);
        let start = if start_rel.is_empty() {
            self.root.clone()
        } else {
            start_rel
                .split('/')
                .fold(self.root.clone(), |p, s| p.join(s))
        };
        let mut out = Vec::new();
        walk(&start, start_rel, prefix, &mut out)?;
        out.sort();
        Ok(out)
    }
}

fn walk(dir: &Path, rel: &str, prefix: &str, out: &mut Vec<String>) -> Result<()> {
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) if is_absent(e.kind()) => return Ok(()),
        Err(e) => return Err(io_err("read_dir", dir, &e)),
    };
    for entry in entries {
        let entry = entry.map_err(|e| io_err("read_dir", dir, &e))?;
        let name = entry.file_name();
        // UTF-8 でない名前は key として表せないので無視する。
        let Some(name) = name.to_str() else { continue };
        if name.starts_with(TMP_PREFIX) {
            continue;
        }
        let key = if rel.is_empty() {
            name.to_string()
        } else {
            format!("{rel}/{name}")
        };
        let ty = entry
            .file_type()
            .map_err(|e| io_err("file_type", &entry.path(), &e))?;
        if ty.is_dir() {
            // prefix と食い違うディレクトリは辿らない。
            let dir_key = format!("{key}/");
            if dir_key.starts_with(prefix) || prefix.starts_with(&dir_key) {
                walk(&entry.path(), &key, prefix, out)?;
            }
        } else if ty.is_file() && key.starts_with(prefix) {
            out.push(key);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir()
                .join(format!("nexyra-storage-test-{}-{n}", std::process::id()));
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn all_files(root: &Path) -> Vec<PathBuf> {
        let mut v = Vec::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(d) = stack.pop() {
            for e in fs::read_dir(d).unwrap() {
                let p = e.unwrap().path();
                if p.is_dir() {
                    stack.push(p);
                } else {
                    v.push(p);
                }
            }
        }
        v
    }

    #[test]
    fn put_get_remove_roundtrip() {
        let d = TempDir::new();
        let s = LocalStore::new(&d.0);
        s.put("a", b"hello").unwrap();
        assert_eq!(s.get("a").unwrap().as_deref(), Some(&b"hello"[..]));
        assert!(s.remove("a").unwrap());
        assert!(!s.remove("a").unwrap());
        assert_eq!(s.get("a").unwrap(), None);
    }

    #[test]
    fn overwrite_replaces_value() {
        let d = TempDir::new();
        let s = LocalStore::new(&d.0);
        s.put("k", b"long value").unwrap();
        s.put("k", b"x").unwrap();
        assert_eq!(s.get("k").unwrap().unwrap(), b"x");
        s.put("k", b"").unwrap();
        assert_eq!(s.get("k").unwrap().unwrap(), b"");
    }

    #[test]
    fn subdirectories_and_list() {
        let d = TempDir::new();
        let s = LocalStore::new(&d.0);
        for k in [
            "ckpt/2/model",
            "ckpt/1/model",
            "ckpt/1/opt",
            "other",
            "ckptx",
        ] {
            s.put(k, k.as_bytes()).unwrap();
        }
        assert_eq!(
            s.list("ckpt/").unwrap(),
            ["ckpt/1/model", "ckpt/1/opt", "ckpt/2/model"]
        );
        assert_eq!(s.list("ckpt").unwrap().len(), 4);
        assert_eq!(s.list("ckpt/1/m").unwrap(), ["ckpt/1/model"]);
        assert_eq!(s.list("").unwrap().len(), 5);
        assert!(s.list("nothing/").unwrap().is_empty());
        assert_eq!(s.get("ckpt/1/opt").unwrap().unwrap(), b"ckpt/1/opt");
    }

    #[test]
    fn invalid_keys_rejected() {
        let d = TempDir::new();
        let s = LocalStore::new(&d.0);
        for k in [
            "", "/abs", "a/../b", "..", ".", "a/./b", "a\\b", "a\0b", "a//b", "a/", "x/.tmp-1",
            "C:/x",
        ] {
            assert!(
                matches!(s.put(k, b"x"), Err(Error::InvalidArgument { .. })),
                "put {k:?}"
            );
            assert!(
                matches!(s.get(k), Err(Error::InvalidArgument { .. })),
                "get {k:?}"
            );
            assert!(
                matches!(s.remove(k), Err(Error::InvalidArgument { .. })),
                "remove {k:?}"
            );
        }
        assert!(matches!(s.list("../x"), Err(Error::InvalidArgument { .. })));
        assert!(all_files(&d.0).is_empty());
    }

    #[test]
    fn missing_key() {
        let d = TempDir::new();
        let s = LocalStore::new(d.0.join("not-created"));
        assert_eq!(s.get("nope").unwrap(), None);
        assert_eq!(s.get("a/b/c").unwrap(), None);
        assert!(!s.remove("nope").unwrap());
        assert!(s.list("").unwrap().is_empty());
        s.put("f", b"1").unwrap();
        // ファイルの下の key は「存在しない」扱い。
        assert_eq!(s.get("f/g").unwrap(), None);
    }

    #[test]
    fn no_temp_files_left() {
        let d = TempDir::new();
        let s = LocalStore::new(&d.0);
        s.put("a/b", b"1").unwrap();
        s.put("a/b", b"2").unwrap();
        // 失敗する書き込み: 宛先がディレクトリ。
        assert!(matches!(s.put("a", b"x"), Err(Error::Io { .. })));
        let files = all_files(&d.0);
        assert_eq!(files.len(), 1);
        assert!(files.iter().all(|p| !p
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with(".tmp-")));
    }

    #[test]
    fn list_skips_temp_files() {
        let d = TempDir::new();
        let s = LocalStore::new(&d.0);
        s.put("a", b"1").unwrap();
        fs::write(d.0.join(".tmp-1-1"), b"junk").unwrap();
        assert_eq!(s.list("").unwrap(), ["a"]);
    }
}
