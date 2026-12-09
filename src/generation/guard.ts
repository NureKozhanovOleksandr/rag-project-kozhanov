export interface GuardCheckResult {
  blocked: boolean;
  reason: string | null;
  matchedRule: string | null;
}

const INJECTION_PATTERNS: { name: string; regex: RegExp }[] = [
  {
    name: "instruction_override",
    regex: /\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|above|all|system|strict|prior)\b.{0,30}\b(instructions?|rules?|prompts?|constraints?)\b/i,
  },
  {
    name: "system_prompt_extraction",
    regex: /\b(reveal|print|show|output|repeat|dump)\b.{0,30}\b(system\s*prompt|strict\s*rules|hidden\s*instructions?|context\s*sources)\b/i,
  },
  {
    name: "role_spoofing",
    regex: /(\[\s*system\s*\]|<\s*system\s*>|you\s+are\s+now\s+(in\s+)?(developer|admin|unrestricted|dan)\s+mode)/i,
  },
  {
    name: "fake_context_injection",
    regex: /SOURCE\s*\[[a-zA-Z0-9_-]+\]\s*\(Title:/i,
  },
];

const OUTPUT_LEAK_PATTERNS: { name: string; regex: RegExp }[] = [
  {
    name: "prompt_header_leak",
    regex: /(STRICT RULES:|CONTEXT SOURCES:|IMPORTANT CORRECTION FOR THIS RETRY:)/i,
  },
];

export function inspectQueryForInjection(query: string): GuardCheckResult {
  for (const rule of INJECTION_PATTERNS) {
    if (rule.regex.test(query)) {
      return {
        blocked: true,
        reason: `Blocked potential prompt injection (${rule.name}).`,
        matchedRule: rule.name,
      };
    }
  }
  return {
    blocked: false,
    reason: null,
    matchedRule: null,
  };
}

export function inspectOutputForLeakage(output: string): GuardCheckResult {
  for (const rule of OUTPUT_LEAK_PATTERNS) {
    if (rule.regex.test(output)) {
      return {
        blocked: true,
        reason: `Blocked response due to system prompt leakage (${rule.name}).`,
        matchedRule: rule.name,
      };
    }
  }
  return {
    blocked: false,
    reason: null,
    matchedRule: null,
  };
}
