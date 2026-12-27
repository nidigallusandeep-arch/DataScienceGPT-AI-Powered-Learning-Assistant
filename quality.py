"""Offline diagnostics for generated answers. Never imports or executes their code."""
import ast
import builtins
import symtable
import re
from collections import defaultdict


def reciprocal_rank_fusion(*ranked_lists, k=60):
    """Fuse rankings using stable item IDs and each item's rank."""
    if k <= 0:
        raise ValueError("k must be positive")
    scores = defaultdict(float)
    for ids in ranked_lists:
        for rank, id_ in enumerate(dict.fromkeys(ids), 1):
            scores[id_] += 1 / (k + rank)
    return sorted(scores, key=lambda i: -scores[i])


def retrieval_metrics(retrieved_ids, relevant_ids, k=5):
    """Binary relevance metrics; precision@k uses k as its denominator."""
    if k < 1:
        raise ValueError("k must be positive")
    relevant = set(relevant_ids)
    retrieved = list(dict.fromkeys(retrieved_ids))[:k]
    hits = len(set(retrieved) & relevant)
    return {
        "precision_at_k": hits / k,
        "recall_at_k": hits / len(relevant) if relevant else 0.0,
        "reciprocal_rank_at_k": next((1 / rank for rank, id_ in
                                    enumerate(retrieved, 1) if id_ in relevant), 0.0),
    }


def _fenced_blocks(answer):
    """Return complete fenced blocks and whether a fence was left open."""
    blocks, fence, lines, language = [], None, [], ""
    for line in answer.splitlines():
        match = re.match(r"^\s*(`{3,}|~{3,})(.*)$", line)
        if fence is None:
            if match:
                fence = match[1]
                language = match[2].strip().lower().split(maxsplit=1)
                language = language[0] if language else ""
                lines = []
        elif match and match[1][0] == fence[0] and len(match[1]) >= len(fence) and not match[2].strip():
            blocks.append((language, "\n".join(lines)))
            fence = None
        else:
            lines.append(line)
    return blocks, fence is not None


def explanation_only(answer):
    """Keep prose, never model-generated fenced code in a bundled reference answer."""
    result, fence = [], None
    for line in answer.splitlines():
        match = re.match(r"^\s*(`{3,}|~{3,})(.*)$", line)
        if fence is None:
            if match:
                fence = match[1]
            else:
                result.append(line)
        elif match and match[1][0] == fence[0] and len(match[1]) >= len(fence) and not match[2].strip():
            fence = None
    return "\n".join(result).strip()


def check_python_blocks(answer):
    count, issues = 0, []
    blocks, unclosed = _fenced_blocks(answer)
    for lang, block in blocks:
        if lang not in {"python", "py", "python3"}:
            continue
        count += 1
        try:
            ast.parse(block)
        except (SyntaxError, ValueError) as exc:
            issues.append(f"Python block {count}, line {getattr(exc, 'lineno', None) or '?'}: {getattr(exc, 'msg', 'invalid syntax')}")
    if unclosed:
        issues.append("An unclosed code fence was detected; the answer may be incomplete.")
    return count, issues


def _api_warnings(trees):
    """Small explicit compatibility rules, not a universal API checker."""
    issues, types, aliases = [], {}, {}
    bad_imports = {
        "langgraph.prebuilt": {"create_retriever_node", "create_llm_node",
                              "create_agent_executor", "create_retrieval_chain"},
        "langgraph.graph": {"State", "Node", "Edge", "Graph", "StateBuilder"},
        "langgraph.tools": {"register_tool", "Tool"},
    }
    constructors = {"BM25Retriever", "FAISS", "ChatOpenAI", "ChatGroq", "StateGraph"}

    def name(node):
        return node.id if isinstance(node, ast.Name) else ""

    def typename(node):
        if isinstance(node, ast.Name):
            return types.get(node.id) or aliases.get(node.id) or (node.id if node.id in constructors else "")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                return typename(node.func)
            if isinstance(node.func, ast.Attribute):
                owner = typename(node.func.value)
                if owner in {"FAISS", "BM25Retriever"} and node.func.attr in {
                    "from_documents", "from_texts", "load_local"
                }:
                    return owner
        return ""

    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name in bad_imports.get(node.module, ()):
                        issues.append(f"Unsupported LangGraph import: {node.module}.{alias.name}. Use StateGraph and ordinary node functions.")
                    if alias.name in constructors:
                        aliases[alias.asname or alias.name] = alias.name
        # Recover simple constructor and factory assignments, including aliases.
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                inferred = typename(node.value)
                if inferred:
                    for target in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                        if isinstance(target, ast.Name):
                            types[target.id] = inferred
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "docsearch":
                issues.append("Check .docsearch: LangChain FAISS has no keyword docsearch API. Build BM25 separately.")
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            method = node.func.attr
            receiver = node.func.value
            typ = typename(receiver)
            receiver_name = name(receiver).lower()
            is_bm25 = typ == "BM25Retriever" or "bm25" in receiver_name
            if is_bm25 and method in {"save_local", "load_local"}:
                issues.append("BM25Retriever has no save_local/load_local API. Persist documents and rebuild BM25.")
            if is_bm25 and method == "get_relevant_documents":
                issues.append("Use BM25Retriever.invoke(query), with k configured on the retriever.")
            if method == "load_local" and (typ == "FAISS" or "faiss" in receiver_name):
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str) and node.args[0].value.endswith((".bin", ".faiss")):
                    issues.append("FAISS.load_local expects an index directory, not an index filename.")
                if any(k.arg == "allow_dangerous_deserialization" and isinstance(k.value, ast.Constant) and k.value.value is True for k in node.keywords):
                    issues.append("FAISS pickle deserialization requires a trusted local index; prefer rebuilding from documents and never load untrusted indexes.")
            if typ == "StateGraph" and method in {"add_state", "register_tool", "run"}:
                issues.append(f"Unsupported StateGraph method: {method}. Compile the graph and use invoke/stream.")
            if typ in {"ChatOpenAI", "ChatGroq"} and method == "invoke" and node.args and isinstance(node.args[0], ast.Dict):
                issues.append("Chat model invoke expects text, messages or a prompt value, not a bare input dictionary.")
    return list(dict.fromkeys(issues))


def _fallback_global_names(code):
    """Conservative symbol-table check when Pyflakes is not installed."""
    try:
        tree = ast.parse(code)
        if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names)
               for n in ast.walk(tree)):
            return []
        table = symtable.symtable(code, "answer.py", "exec")
    except (SyntaxError, ValueError):
        return []
    known = set(dir(builtins)) | {"__file__", "__package__", "__spec__", "__cached__"}
    for symbol in table.get_symbols():
        if symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace():
            known.add(symbol.get_name())
    tables = [table]
    for scope in tables:
        tables.extend(scope.get_children())
        for symbol in scope.get_symbols():
            if symbol.is_global() and symbol.is_assigned():
                known.add(symbol.get_name())
    undefined = set()
    for scope in tables:
        for symbol in scope.get_symbols():
            if symbol.is_global() and symbol.is_referenced() and symbol.get_name() not in known:
                undefined.add(symbol.get_name())
    return [f"Possible undefined name: {name} (offline symbol-table check)"
            for name in sorted(undefined)][:8]


def static_diagnostics(answer):
    """API compatibility checks plus optional Pyflakes name analysis."""
    blocks, _ = _fenced_blocks(answer)
    code_blocks = [code for lang, code in blocks if lang in {"python", "py", "python3"}]
    trees = []
    for code in code_blocks:
        try:
            trees.append(ast.parse(code))
        except (SyntaxError, ValueError):
            continue
    issues = _api_warnings(trees)
    # API rules still run if optional Pyflakes is unavailable.
    try:
        import io
        from pyflakes.api import check
        from pyflakes.reporter import Reporter
    except ImportError:
        return list(dict.fromkeys(issues + _fallback_global_names("\n\n".join(code_blocks))))[:12]
    if code_blocks:
        output, errors = io.StringIO(), io.StringIO()
        try:
            check("\n\n".join(code_blocks)[:80000], "answer.py", Reporter(output, errors))
            for line in output.getvalue().splitlines():
                if "undefined name" in line or "referenced before assignment" in line:
                    issues.append(line[:240])
        except Exception:
            issues.append("Static name analysis could not complete.")
    return list(dict.fromkeys(issues))[:12]


def answer_issues(answer):
    _, syntax = check_python_blocks(answer)
    return syntax + static_diagnostics(answer)


def code_notice(answer):
    count, _ = check_python_blocks(answer)
    issues = answer_issues(answer)
    if issues:
        return "Code check: " + "; ".join(issues[:4]) + ". Code was not executed."
    if count:
        return f"Python syntax checked ({count} block{'s' if count != 1 else ''}). Static name analysis when available; imports, logic and runtime behavior have not been tested."
    return ""
