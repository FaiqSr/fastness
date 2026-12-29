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

/// Render markdown text into styled `ratatui` Lines with `syntect` syntax highlighting
/// and aligned Unicode box-drawing tables.
pub fn render_markdown(md: &str, prefix: &str) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    let mut in_code = false;
    let mut code_lang = String::new();
    let mut code_buf = Vec::new();
    let mut table_buf: Vec<&str> = Vec::new();

    let flush_table = |out: &mut Vec<Line<'static>>, buf: &mut Vec<&str>| {
        if !buf.is_empty() {
            out.extend(render_table_block(buf, prefix));
            buf.clear();
        }
    };

    for raw in md.lines() {
        if let Some(fence) = raw.trim_start().strip_prefix("```") {
            flush_table(&mut lines, &mut table_buf);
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

        let trimmed = raw.trim();
        if trimmed.starts_with('|') && trimmed.ends_with('|') && trimmed.len() >= 3 {
            table_buf.push(trimmed);
            continue;
        } else {
            flush_table(&mut lines, &mut table_buf);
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

    flush_table(&mut lines, &mut table_buf);
    if in_code && !code_buf.is_empty() {
        lines.extend(render_code_block(&code_buf, &code_lang, prefix));
    }

    lines
}

fn is_separator_row(row: &str) -> bool {
    let inner = row.trim_matches('|');
    !inner.is_empty()
        && inner
            .split('|')
            .all(|cell| {
                let c = cell.trim();
                !c.is_empty() && c.chars().all(|ch| ch == '-' || ch == ':' || ch == ' ')
            })
}

fn split_table_cells(row: &str) -> Vec<String> {
    row.trim_matches('|')
        .split('|')
        .map(|c| c.trim().to_string())
        .collect()
}

fn cell_display_width(text: &str) -> usize {
    // Strip markdown inline tokens (` and **) for accurate column alignment
    let clean = text.replace('`', "").replace("**", "");
    clean
        .chars()
        .map(|c| if c.is_ascii() { 1 } else { 2 })
        .sum()
}

fn render_table_block(rows: &[&str], prefix: &str) -> Vec<Line<'static>> {
    let mut parsed: Vec<(Vec<String>, bool)> = Vec::new(); // (cells, is_header)
    let mut has_header_sep = false;
    for (idx, r) in rows.iter().enumerate() {
        if is_separator_row(r) {
            if idx == 1 && !parsed.is_empty() {
                parsed[0].1 = true;
                has_header_sep = true;
            }
            continue;
        }
        parsed.push((split_table_cells(r), false));
    }
    if parsed.is_empty() {
        return Vec::new();
    }

    let cols = parsed.iter().map(|(r, _)| r.len()).max().unwrap_or(1);
    let mut widths = vec![0usize; cols];
    for (cells, _) in &parsed {
        for (i, cell) in cells.iter().enumerate() {
            widths[i] = widths[i].max(cell_display_width(cell));
        }
    }

    let bstyle = Style::default().fg(Theme::BORDER);
    let make_border = |left: &str, mid: &str, right: &str| {
        let segs: Vec<String> = widths.iter().map(|w| "─".repeat(w + 2)).collect();
        Line::from(vec![
            Span::raw(prefix.to_string()),
            Span::styled(format!("{left}{}{right}", segs.join(mid)), bstyle),
        ])
    };

    let mut out = Vec::new();
    out.push(make_border("┌", "┬", "┐"));

    for (ri, (cells, is_header)) in parsed.iter().enumerate() {
        let mut spans = vec![Span::raw(prefix.to_string())];
        for (ci, w) in widths.iter().enumerate() {
            spans.push(Span::styled("│ ", bstyle));
            let cell = cells.get(ci).map(|s| s.as_str()).unwrap_or("");
            let cw = cell_display_width(cell);
            let pad = w.saturating_sub(cw);
            if *is_header {
                spans.push(Span::styled(
                    cell.replace('`', "").replace("**", ""),
                    Style::default()
                        .fg(Theme::ACCENT)
                        .add_modifier(Modifier::BOLD),
                ));
            } else {
                let clean_cell = cell.replace('`', "").replace("**", "");
                spans.push(Span::styled(clean_cell, Theme::text()));
            }
            spans.push(Span::raw(format!("{} ", " ".repeat(pad))));
        }
        spans.push(Span::styled("│", bstyle));
        out.push(Line::from(spans));

        if *is_header && has_header_sep && ri + 1 < parsed.len() {
            out.push(make_border("├", "┼", "┤"));
        }
    }

    out.push(make_border("└", "┴", "┘"));
    out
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
