//! 固定文字列を返す Completer で 127.0.0.1:18080 に API サーバーを立ち上げる例。
//!
//! `curl -s localhost:18080/v1/completions -d '{"prompt":"hi"}'`

use nexyra_api::{Completer, CompletionRequest, CompletionResponse, Result, Server};

struct Echo;

impl Completer for Echo {
    fn complete(&self, req: &CompletionRequest) -> Result<CompletionResponse> {
        Ok(CompletionResponse {
            text: format!("echo: {}", req.prompt),
            model: "nexyra-kotova".to_string(),
        })
    }
}

fn main() -> Result<()> {
    let server = Server::bind("127.0.0.1:18080", Echo)?;
    println!("listening on http://{}", server.addr());
    loop {
        std::thread::sleep(std::time::Duration::from_secs(3600));
    }
}
