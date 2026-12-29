use anyhow::{Context, Result};
use scraper::{Html, Selector};
use serde_json::Value;
use std::time::Duration;

fn build_client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(20))
        .user_agent("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0 Safari/537.36")
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

pub async fn web_search(args: &Value, searxng_url: Option<&str>) -> Result<String> {
    let query = args
        .get("query")
        .and_then(|v| v.as_str())
        .context("missing `query` string")?;
    let max_results = args
        .get("max_results")
        .and_then(|v| v.as_u64())
        .unwrap_or(6)
        .clamp(1, 15) as usize;

    let client = build_client();

    if let Some(sx) = searxng_url {
        let url = format!(
            "{}/search?q={}&format=json",
            sx.trim_end_matches('/'),
            urlencoding::encode(query)
        );
        let resp = client.get(&url).send().await?;
        let val: Value = resp.json().await?;
        let mut out = Vec::new();
        if let Some(items) = val.get("results").and_then(|x| x.as_array()) {
            for (i, item) in items.iter().take(max_results).enumerate() {
                let title = item.get("title").and_then(|x| x.as_str()).unwrap_or("");
                let link = item.get("url").and_then(|x| x.as_str()).unwrap_or("");
                let snippet = item.get("content").and_then(|x| x.as_str()).unwrap_or("");
                out.push(format!("{}. {}\n   {}\n   {}", i + 1, title, link, snippet.trim()));
            }
        }
        return Ok(if out.is_empty() {
            format!("No results for '{query}'")
        } else {
            out.join("\n\n")
        });
    }

    // Default: DuckDuckGo HTML endpoint (no API key needed)
    let url = format!(
        "https://html.duckduckgo.com/html/?q={}",
        urlencoding::encode(query)
    );
    let html = client
        .get(&url)
        .send()
        .await
        .context("failed querying DuckDuckGo")?
        .text()
        .await?;

    Ok(parse_ddg_html(&html, max_results))
}

pub fn parse_ddg_html(html: &str, max_results: usize) -> String {
    let doc = Html::parse_document(html);
    let result_sel = Selector::parse("div.result").unwrap();
    let title_sel = Selector::parse("a.result__a").unwrap();
    let snippet_sel = Selector::parse("a.result__snippet, div.result__snippet").unwrap();

    let mut out = Vec::new();
    for (i, el) in doc.select(&result_sel).take(max_results).enumerate() {
        let title_el = el.select(&title_sel).next();
        let title = title_el
            .map(|e| e.text().collect::<String>().trim().to_string())
            .unwrap_or_default();
        let href = title_el
            .and_then(|e| e.value().attr("href"))
            .map(clean_ddg_url)
            .unwrap_or_default();
        let snippet = el
            .select(&snippet_sel)
            .next()
            .map(|e| e.text().collect::<String>().trim().to_string())
            .unwrap_or_default();

        if title.is_empty() && href.is_empty() {
            continue;
        }
        out.push(format!("{}. {}\n   {}\n   {}", i + 1, title, href, snippet));
    }

    if out.is_empty() {
        "No search results found.".to_string()
    } else {
        out.join("\n\n")
    }
}

fn clean_ddg_url(raw: &str) -> String {
    if let Some(idx) = raw.find("uddg=") {
        let rest = &raw[idx + 5..];
        let encoded = rest.split('&').next().unwrap_or(rest);
        urlencoding::decode(encoded)
            .map(|s| s.into_owned())
            .unwrap_or_else(|_| raw.to_string())
    } else {
        raw.to_string()
    }
}

pub async fn web_fetch(args: &Value) -> Result<String> {
    let url = args
        .get("url")
        .and_then(|v| v.as_str())
        .context("missing `url` string")?;

    let client = build_client();
    let resp = client
        .get(url)
        .send()
        .await
        .with_context(|| format!("failed fetching {url}"))?;
    let status = resp.status();
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let body = resp.text().await?;

    if !status.is_success() {
        anyhow::bail!("HTTP {status} fetching {url}");
    }

    if content_type.contains("text/html") || body.trim_start().starts_with('<') {
        Ok(html_to_clean_text(&body))
    } else {
        Ok(body)
    }
}

pub fn html_to_clean_text(html: &str) -> String {
    let doc = Html::parse_document(html);
    let title_sel = Selector::parse("title").unwrap();
    let title = doc
        .select(&title_sel)
        .next()
        .map(|e| e.text().collect::<String>().trim().to_string())
        .unwrap_or_default();

    let body_sel = Selector::parse("main, article, body").unwrap();
    let root = doc.select(&body_sel).next();

    let mut text = String::new();
    if !title.is_empty() {
        text.push_str(&format!("# {title}\n\n"));
    }

    if let Some(el) = root {
        extract_node_text(el, &mut text, false);
    }

    text.lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

fn extract_node_text(node: scraper::ElementRef<'_>, text: &mut String, skip: bool) {
    let tag = node.value().name();
    let now_skip = skip
        || matches!(
            tag,
            "script" | "style" | "noscript" | "svg" | "nav" | "footer" | "aside"
        );
    if now_skip {
        return;
    }
    let is_block = matches!(
        tag,
        "p" | "div" | "br" | "li" | "h1" | "h2" | "h3" | "h4" | "tr" | "section" | "article"
    );
    if is_block && !text.ends_with('\n') && !text.is_empty() {
        text.push('\n');
    }
    for child in node.children() {
        if let Some(child_el) = scraper::ElementRef::wrap(child) {
            extract_node_text(child_el, text, false);
        } else if let Some(t) = child.value().as_text() {
            let s = t.trim();
            if !s.is_empty() {
                if !text.ends_with('\n') && !text.ends_with(' ') && !text.is_empty() {
                    text.push(' ');
                }
                text.push_str(s);
            }
        }
    }
    if is_block && !text.ends_with('\n') && !text.is_empty() {
        text.push('\n');
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ddg_results() {
        let html = r#"
        <div class="result">
          <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Frust-lang.org">Rust Lang</a>
          <a class="result__snippet">A systems programming language.</a>
        </div>"#;
        let out = parse_ddg_html(html, 5);
        assert!(out.contains("Rust Lang"));
        assert!(out.contains("https://rust-lang.org"));
        assert!(out.contains("A systems programming language."));
    }

    #[test]
    fn strips_script_and_style_noise() {
        let html = r#"<html><head><title>Hello</title></head><body><script>var x=1;</script><style>body{color:red}</style><p>Real content</p></body></html>"#;
        let clean = html_to_clean_text(html);
        assert!(clean.contains("# Hello"));
        assert!(clean.contains("Real content"));
        assert!(!clean.contains("var x=1"));
        assert!(!clean.contains("color:red"));
    }
}
