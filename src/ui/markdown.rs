use crate::ui::theme::Theme;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use std::sync::OnceLock;
use syntect::easy::HighlightLines;
use syntect::highlighting::ThemeSet;
use syntect::parsing::SyntaxSet;

static SYNTAX_SET: OnceLock<SyntaxSet> = OnceLock::new();
static THEME_SET: OnceLock<ThemeSet> = OnceLock::new();

fn syntax_set() -> &'static SyntaxSet {
    SYNTAX_SET.get_or_init(SyntaxSet::load_defaults_newlines)
}

fn theme_set() -> &'static ThemeSet {
    THEME_SET.get_or_init(ThemeSet::load_defaults)
}

/// Render markdown text into styled `ratatui` Lines with `syntect` syntax highlighting.
pub fn render_markdown(md: &str, prefix: &str) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    let mut in_code = false;
    let mut code_lang = String::new();
    let mut code_buf = Vec::new();

    for raw in md.lines() {
        if let Some(fence) = raw.trim_start().strip_prefix("```") {
            if in_code {
                lines.extend(render_code_block(&code_buf, &code_lang, prefix));
                code_buf.clear();
                code_lang.clear();
                in_code = false;
            } else {
                in_code = true;
                code_lang = fence.trim().to_string();
            }
            continue;
        }

        if in_code {
            code_buf.push(raw.to_string());
            continue;
        }

        if let Some(h) = raw.strip_prefix("### ") {
            lines.push(Line::from(vec![
                Span::raw(prefix.to_string()),
                Span::styled(
                    h.to_string(),
                    Style::default()
                        .fg(Theme::ACCENT)
                        .add_modifier(Modifier::BOLD),
                ),
            ]));
        } else if let Some(h) = raw.strip_prefix("## ") {
            lines.push(Line::from(vec![
                Span::raw(prefix.to_string()),
                Span::styled(
                    h.to_string(),
                    Style::default()
                        .fg(Theme::ACCENT)
                        .add_modifier(Modifier::BOLD),
                ),
            ]));
        } else if let Some(h) = raw.strip_prefix("# ") {
            lines.push(Line::from(vec![
                Span::raw(prefix.to_string()),
                Span::styled(
                    h.to_string(),
                    Style::default()
                        .fg(Color::White)
                        .add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
                ),
            ]));
        } else if let Some(bullet) = raw
            .strip_prefix("- ")
            .or_else(|| raw.strip_prefix("* "))
        {
            let mut spans = vec![
                Span::raw(prefix.to_string()),
                Span::styled("• ", Style::default().fg(Theme::ACCENT)),
            ];
            spans.extend(parse_inline(bullet));
            lines.push(Line::from(spans));
        } else {
            let mut spans = vec![Span::raw(prefix.to_string())];
            spans.extend(parse_inline(raw));
            lines.push(Line::from(spans));
        }
    }

    if in_code && !code_buf.is_empty() {
        lines.extend(render_code_block(&code_buf, &code_lang, prefix));
    }

    lines
}

fn render_code_block(code_lines: &[String], lang: &str, prefix: &str) -> Vec<Line<'static>> {
    let mut out = Vec::new();
    let header = if lang.is_empty() {
        "code".to_string()
    } else {
        lang.to_string()
    };
    out.push(Line::from(vec![
        Span::raw(prefix.to_string()),
        Span::styled(
            format!("┌─ {header}"),
            Style::default().fg(Theme::TEXT_MUTED).bg(Theme::BG_CODE),
        ),
    ]));

    let ss = syntax_set();
    let ts = theme_set();
    let syntax = ss
        .find_syntax_by_token(lang)
        .unwrap_or_else(|| ss.find_syntax_plain_text());
    let theme = &ts.themes["base16-ocean.dark"];
    let mut hl = HighlightLines::new(syntax, theme);

    for line in code_lines {
        let mut spans = vec![
            Span::raw(prefix.to_string()),
            Span::styled("│ ", Style::default().fg(Theme::BORDER).bg(Theme::BG_CODE)),
        ];
        if let Ok(ranges) = hl.highlight_line(&format!("{line}\n"), ss) {
            for (style, text) in ranges {
                let clean = text.trim_end_matches('\n');
                if clean.is_empty() {
                    continue;
                }
                let fg = Color::Rgb(style.foreground.r, style.foreground.g, style.foreground.b);
                spans.push(Span::styled(
                    clean.to_string(),
                    Style::default().fg(fg).bg(Theme::BG_CODE),
                ));
            }
        } else {
            spans.push(Span::styled(
                line.clone(),
                Style::default().fg(Theme::TEXT).bg(Theme::BG_CODE),
            ));
        }
        out.push(Line::from(spans));
    }

    out.push(Line::from(vec![
        Span::raw(prefix.to_string()),
        Span::styled(
            "└─",
            Style::default().fg(Theme::TEXT_MUTED).bg(Theme::BG_CODE),
        ),
    ]));
    out
}

fn parse_inline(text: &str) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let mut chars = text.chars().peekable();
    let mut buf = String::new();

    while let Some(c) = chars.next() {
        if c == '`' {
            if !buf.is_empty() {
                spans.push(Span::styled(std::mem::take(&mut buf), Theme::text()));
            }
            let mut code = String::new();
            for nc in chars.by_ref() {
                if nc == '`' {
                    break;
                }
                code.push(nc);
            }
            spans.push(Span::styled(
                format!(" {code} "),
                Style::default().fg(Theme::OK).bg(Theme::BG_CODE),
            ));
        } else if c == '*' && chars.peek() == Some(&'*') {
            chars.next();
            if !buf.is_empty() {
                spans.push(Span::styled(std::mem::take(&mut buf), Theme::text()));
            }
            let mut bold = String::new();
            while let Some(nc) = chars.next() {
                if nc == '*' && chars.peek() == Some(&'*') {
                    chars.next();
                    break;
                }
                bold.push(nc);
            }
            spans.push(Span::styled(
                bold,
                Theme::text().add_modifier(Modifier::BOLD),
            ));
        } else {
            buf.push(c);
        }
    }

    if !buf.is_empty() {
        spans.push(Span::styled(buf, Theme::text()));
    }
    spans
}
