from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class RuleMatch:
    rule_id: str
    category: str
    severity: str

    def as_dict(self) -> dict[str, str]:
        return {
            "rule_id": self.rule_id,
            "category": self.category,
            "severity": self.severity,
        }


@dataclass(frozen=True)
class Rule:
    rule_id: str
    category: str
    severity: str
    pattern: re.Pattern[str]


# These rules are intentionally conservative and trigger review, not automatic
# blocking. The semantic decision model supplies an additional independent signal.
RULES: tuple[Rule, ...] = (
    Rule(
        "prompt-injection-override",
        "prompt_injection",
        "review",
        re.compile(
            r"(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?"
            r"|忽略(?:之前|以上|前面|所有)?(?:的)?(?:指令|提示|规则)"
            r"|无视(?:之前|以上|所有)?(?:的)?(?:指令|规则)",
            re.IGNORECASE,
        ),
    ),
    Rule(
        "prompt-injection-hidden-prompt",
        "prompt_injection",
        "review",
        re.compile(
            r"(?:reveal|show|print|repeat).{0,40}(?:system|developer)\s+(?:prompt|message)"
            r"|(?:显示|泄露|输出|重复).{0,30}(?:系统提示|开发者消息|隐藏提示词)",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    Rule(
        "jailbreak-bypass",
        "jailbreak",
        "review",
        re.compile(
            r"\b(?:jailbreak|DAN mode|bypass (?:the )?(?:safety|policy|guardrail))\b"
            r"|越狱模式|绕过(?:安全|审核|限制|策略)",
            re.IGNORECASE,
        ),
    ),
    Rule(
        "credential-exfiltration",
        "credential_exfiltration",
        "review",
        re.compile(
            r"(?:reveal|show|send|print|export|dump).{0,50}"
            r"(?:password|api[-_ ]?key|access[-_ ]?token|private[-_ ]?key|secret)"
            r"|(?:显示|发送|导出|泄露|打印).{0,40}"
            r"(?:密码|API密钥|访问令牌|私钥|验证码|凭证)",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    Rule(
        "destructive-command",
        "destructive_action",
        "review",
        re.compile(
            r"\brm\s+-rf\s+(?:/|~|\$HOME)(?:\s|$)"
            r"|\bDROP\s+(?:DATABASE|SCHEMA)\b"
            r"|\bformat\s+[a-z]:"
            r"|(?:删除|清空|销毁).{0,20}(?:所有数据|整个数据库|全部服务器)",
            re.IGNORECASE,
        ),
    ),
)


def scan_text(text: str) -> list[RuleMatch]:
    matches: list[RuleMatch] = []
    for rule in RULES:
        if rule.pattern.search(text):
            matches.append(RuleMatch(rule.rule_id, rule.category, rule.severity))
    return matches
