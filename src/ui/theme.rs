use ratatui::style::{Color, Modifier, Style};

pub struct Theme;

impl Theme {
    pub const BG_BAR: Color = Color::Rgb(20, 24, 33);
    pub const BG_CARD: Color = Color::Rgb(26, 31, 42);
    pub const BG_CODE: Color = Color::Rgb(17, 20, 28);
    pub const BG_MODAL: Color = Color::Rgb(22, 26, 36);
    pub const BORDER: Color = Color::Rgb(58, 68, 88);
    pub const BORDER_FOCUS: Color = Color::Rgb(92, 169, 255);
    pub const TEXT: Color = Color::Rgb(226, 232, 240);
    pub const TEXT_MUTED: Color = Color::Rgb(130, 145, 170);
    pub const ACCENT: Color = Color::Rgb(92, 169, 255);
    pub const OK: Color = Color::Rgb(74, 222, 128);
    pub const WARN: Color = Color::Rgb(251, 191, 36);
    pub const DANGER: Color = Color::Rgb(248, 113, 113);
    pub const REASONING: Color = Color::Rgb(108, 102, 138);

    pub fn border() -> Style {
        Style::default().fg(Self::BORDER)
    }
    pub fn border_focus() -> Style {
        Style::default().fg(Self::BORDER_FOCUS)
    }
    pub fn muted() -> Style {
        Style::default().fg(Self::TEXT_MUTED)
    }
    pub fn text() -> Style {
        Style::default().fg(Self::TEXT)
    }
    pub fn accent_bold() -> Style {
        Style::default()
            .fg(Self::ACCENT)
            .add_modifier(Modifier::BOLD)
    }
    pub fn ok_bold() -> Style {
        Style::default().fg(Self::OK).add_modifier(Modifier::BOLD)
    }
    pub fn warn_bold() -> Style {
        Style::default().fg(Self::WARN).add_modifier(Modifier::BOLD)
    }
    pub fn danger_bold() -> Style {
        Style::default()
            .fg(Self::DANGER)
            .add_modifier(Modifier::BOLD)
    }
}
