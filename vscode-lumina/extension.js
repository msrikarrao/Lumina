const vscode = require("vscode");

const tokenLegend = new vscode.SemanticTokensLegend(
  ["variable"],
  ["readonly"]
);

function maskCommentsAndStrings(source) {
  const chars = source.split("");
  let state = "code";
  let quote = "";

  for (let i = 0; i < source.length; i++) {
    const current = source[i];
    const next = source[i + 1];

    if (state === "line-comment") {
      if (current === "\n") {
        state = "code";
      } else {
        chars[i] = " ";
      }
    } else if (state === "block-comment") {
      if (current === "*" && next === "/") {
        chars[i] = " ";
        chars[i + 1] = " ";
        i++;
        state = "code";
      } else if (current !== "\n") {
        chars[i] = " ";
      }
    } else if (state === "string") {
      if (current === "\\") {
        chars[i] = " ";
        if (next !== undefined && next !== "\n") {
          chars[i + 1] = " ";
          i++;
        }
      } else if (current === quote) {
        chars[i] = " ";
        state = "code";
      } else if (current !== "\n") {
        chars[i] = " ";
      }
    } else if (current === "/" && next === "/") {
      chars[i] = " ";
      chars[i + 1] = " ";
      i++;
      state = "line-comment";
    } else if (current === "/" && next === "*") {
      chars[i] = " ";
      chars[i + 1] = " ";
      i++;
      state = "block-comment";
    } else if (current === "\"" || current === "'") {
      chars[i] = " ";
      quote = current;
      state = "string";
    }
  }

  return chars.join("");
}

function getScopes(code) {
  const scopes = [{ parent: null }];
  const scopeAt = new Array(code.length);
  const stack = [0];

  for (let i = 0; i < code.length; i++) {
    if (code[i] === "}" && stack.length > 1) {
      stack.pop();
    }

    scopeAt[i] = stack[stack.length - 1];

    if (code[i] === "{") {
      scopes.push({ parent: stack[stack.length - 1] });
      stack.push(scopes.length - 1);
    }
  }

  return { scopes, scopeAt };
}

function provideConstTokens(document) {
  const source = document.getText();
  const code = maskCommentsAndStrings(source);
  const { scopes, scopeAt } = getScopes(code);
  const constNames = new Map();
  const declarationPattern =
    /\bconst\s+[A-Za-z_][A-Za-z0-9_]*(?:\s*\[\])?\s+([A-Za-z_][A-Za-z0-9_]*)\b/g;
  let match;

  while ((match = declarationPattern.exec(code)) !== null) {
    const nameIndex = match.index + match[0].lastIndexOf(match[1]);
    const scopeId = scopeAt[nameIndex];
    if (!constNames.has(scopeId)) {
      constNames.set(scopeId, new Set());
    }
    constNames.get(scopeId).add(match[1]);
  }

  const builder = new vscode.SemanticTokensBuilder(tokenLegend);
  const identifierPattern = /\b[A-Za-z_][A-Za-z0-9_]*\b/g;

  while ((match = identifierPattern.exec(code)) !== null) {
    let previous = match.index - 1;
    while (previous >= 0 && /\s/.test(code[previous])) {
      previous--;
    }
    if (previous >= 0 && code[previous] === ".") {
      continue;
    }

    let scopeId = scopeAt[match.index];
    let isConst = false;
    while (scopeId !== null) {
      if (constNames.get(scopeId) && constNames.get(scopeId).has(match[0])) {
        isConst = true;
        break;
      }
      scopeId = scopes[scopeId].parent;
    }
    if (!isConst) {
      continue;
    }

    const start = document.positionAt(match.index);
    const end = document.positionAt(match.index + match[0].length);
    builder.push(start, end, "variable", ["readonly"]);
  }

  return builder.build();
}

function activate(context) {
  const provider = {
    provideDocumentSemanticTokens(document) {
      return provideConstTokens(document);
    }
  };

  context.subscriptions.push(
    vscode.languages.registerDocumentSemanticTokensProvider(
      { language: "lumina" },
      provider,
      tokenLegend
    )
  );
}

function deactivate() {}

module.exports = { activate, deactivate };
