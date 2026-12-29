use anyhow::Result;
use serde_json::Value;

#[cfg(feature = "browser")]
mod inner {
    use anyhow::{Context, Result};
    use chromiumoxide::browser::{Browser, BrowserConfig};
    use chromiumoxide::Page;
    use futures_util::StreamExt;
    use serde_json::Value;
    use std::path::PathBuf;
    use tokio::sync::Mutex;

    pub struct BrowserSession {
        browser: Option<Browser>,
        page: Option<Page>,
        chrome_override: Option<String>,
    }

    impl BrowserSession {
        pub fn new(chrome_override: Option<String>) -> Self {
            Self {
                browser: None,
                page: None,
                chrome_override,
            }
        }

        fn find_chrome(&self) -> Option<PathBuf> {
            if let Some(custom) = &self.chrome_override {
                let p = PathBuf::from(custom);
                if p.exists() {
                    return Some(p);
                }
            }
            for bin in [
                "brave-browser",
                "chromium",
                "chromium-browser",
                "google-chrome",
            ] {
                if let Ok(output) = std::process::Command::new("which").arg(bin).output() {
                    if output.status.success() {
                        let s = String::from_utf8_lossy(&output.stdout).trim().to_string();
                        if !s.is_empty() {
                            return Some(PathBuf::from(s));
                        }
                    }
                }
            }
            None
        }

        async fn ensure_page(&mut self) -> Result<Page> {
            if let Some(p) = &self.page {
                return Ok(p.clone());
            }
            let chrome = self.find_chrome().context(
                "No Chromium-based browser found (tried brave-browser, chromium, chromium-browser, google-chrome). Install one or set FASTNESS_CHROME_PATH.",
            )?;

            let cfg = BrowserConfig::builder()
                .chrome_executable(chrome)
                .arg("--headless=new")
                .arg("--disable-gpu")
                .arg("--no-sandbox")
                .build()
                .map_err(|e| anyhow::anyhow!("browser config error: {e}"))?;

            let (browser, mut handler) = Browser::launch(cfg)
                .await
                .context("failed launching headless Chromium/Brave via CDP")?;

            tokio::spawn(async move {
                while let Some(_evt) = handler.next().await {}
            });

            let page = browser
                .new_page("about:blank")
                .await
                .context("failed opening browser tab")?;

            self.browser = Some(browser);
            self.page = Some(page.clone());
            Ok(page)
        }

        async fn snapshot_page(page: &Page) -> Result<String> {
            let js = r#"(() => {
                const title = document.title || '';
                const url = location.href;
                const text = (document.body?.innerText || '').replace(/\s+\n/g, '\n').trim().slice(0, 4500);
                const interactive = [...document.querySelectorAll('a,button,input,textarea,select')]
                    .slice(0, 25)
                    .map(el => {
                        const tag = el.tagName.toLowerCase();
                        const id = el.id ? '#' + el.id : '';
                        const name = el.getAttribute('name') ? `[name="${el.getAttribute('name')}"]` : '';
                        const label = (el.innerText || el.getAttribute('placeholder') || el.getAttribute('aria-label') || '').trim().slice(0, 40);
                        return `${tag}${id}${name}: ${label}`;
                    })
                    .join('\n');
                return `Title: ${title}\nURL: ${url}\n\n${text}\n\nInteractive:\n${interactive}`;
            })()"#;
            let val: String = page.evaluate(js).await?.into_value()?;
            Ok(val)
        }

        pub async fn open(&mut self, args: &Value) -> Result<String> {
            let url = args
                .get("url")
                .and_then(|v| v.as_str())
                .context("missing `url` string")?;
            let page = self.ensure_page().await?;
            page.goto(url).await?;
            let _ = page.wait_for_navigation().await;
            Self::snapshot_page(&page).await
        }

        pub async fn click(&mut self, args: &Value) -> Result<String> {
            let selector = args
                .get("selector")
                .and_then(|v| v.as_str())
                .context("missing `selector` string")?;
            let page = self.ensure_page().await?;
            let el = page.find_element(selector).await?;
            el.click().await?;
            tokio::time::sleep(std::time::Duration::from_millis(400)).await;
            Self::snapshot_page(&page).await
        }

        pub async fn type_text(&mut self, args: &Value) -> Result<String> {
            let selector = args
                .get("selector")
                .and_then(|v| v.as_str())
                .context("missing `selector` string")?;
            let text = args
                .get("text")
                .and_then(|v| v.as_str())
                .context("missing `text` string")?;
            let page = self.ensure_page().await?;
            let el = page.find_element(selector).await?;
            el.click().await?;
            el.type_str(text).await?;
            Ok(format!("Typed into '{selector}'"))
        }

        pub async fn eval_js(&mut self, args: &Value) -> Result<String> {
            let js = args
                .get("js")
                .and_then(|v| v.as_str())
                .context("missing `js` string")?;
            let page = self.ensure_page().await?;
            let val: serde_json::Value = page.evaluate(js).await?.into_value()?;
            Ok(serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string()))
        }

        pub async fn shutdown(&mut self) {
            if let Some(mut b) = self.browser.take() {
                let _ = b.close().await;
            }
            self.page = None;
        }
    }

    pub struct SharedBrowser(Mutex<BrowserSession>);

    impl SharedBrowser {
        pub fn new(chrome_override: Option<String>) -> Self {
            Self(Mutex::new(BrowserSession::new(chrome_override)))
        }
        pub async fn open(&self, args: &Value) -> Result<String> {
            self.0.lock().await.open(args).await
        }
        pub async fn click(&self, args: &Value) -> Result<String> {
            self.0.lock().await.click(args).await
        }
        pub async fn type_text(&self, args: &Value) -> Result<String> {
            self.0.lock().await.type_text(args).await
        }
        pub async fn eval_js(&self, args: &Value) -> Result<String> {
            self.0.lock().await.eval_js(args).await
        }
        pub async fn shutdown(&self) {
            self.0.lock().await.shutdown().await
        }
    }
}

#[cfg(not(feature = "browser"))]
mod inner {
    use anyhow::Result;
    use serde_json::Value;

    pub struct SharedBrowser;

    impl SharedBrowser {
        pub fn new(_chrome_override: Option<String>) -> Self {
            Self
        }
        pub async fn open(&self, _args: &Value) -> Result<String> {
            anyhow::bail!("browser feature disabled at compile time")
        }
        pub async fn click(&self, _args: &Value) -> Result<String> {
            anyhow::bail!("browser feature disabled at compile time")
        }
        pub async fn type_text(&self, _args: &Value) -> Result<String> {
            anyhow::bail!("browser feature disabled at compile time")
        }
        pub async fn eval_js(&self, _args: &Value) -> Result<String> {
            anyhow::bail!("browser feature disabled at compile time")
        }
        pub async fn shutdown(&self) {}
    }
}

pub use inner::SharedBrowser;

pub async fn dispatch(
    browser: &SharedBrowser,
    name: &str,
    args: &Value,
) -> Result<String> {
    match name {
        "browser_open" => browser.open(args).await,
        "browser_click" => browser.click(args).await,
        "browser_type" => browser.type_text(args).await,
        "browser_eval" => browser.eval_js(args).await,
        _ => anyhow::bail!("unknown browser tool '{name}'"),
    }
}
