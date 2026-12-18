"""Bounded interpreter for a TypeScript async function body. No JS engine or eval."""
from __future__ import annotations

import time


class ProgramError(ValueError):
    pass


def _require(condition, message="语法不在允许的 TypeScript 子集中。"):
    if not condition:
        raise ProgramError(message)


def _children(node):
    return [child for child in node.named_children if child.type != "comment"]


def _text(node):
    return node.text.decode("utf-8")


def _identifier(node):
    _require(node is not None and node.type == "identifier")
    return _text(node)


def _field(node, name):
    child = node.child_by_field_name(name)
    _require(child is not None)
    return child


def _one(node):
    children = _children(node)
    _require(len(children) == 1)
    return children[0]


def _call(node):
    _require(node.type == "call_expression")
    return _field(node, "function"), _one(_field(node, "arguments"))


class _Interpreter:
    """Only strings, lists and opaque report/summary handles exist in this scope."""

    def __init__(self, tool, genres, invoke, summarize):
        self.tool = tool
        self.genres = tuple(genres)
        self.invoke = invoke
        self.summarize = summarize
        self.reports = []
        self.rows = []
        self.steps = 0
        self.deadline = time.monotonic() + 120

    def tick(self):
        self.steps += 1
        _require(self.steps <= 1000 and time.monotonic() < self.deadline, "程序超出步数或时间限制。")

    def expression(self, node, scope):
        self.tick()
        if node.type == "identifier":
            name = _identifier(node)
            _require(name in scope, "只能引用已声明变量和预置的 genres。")
            return scope[name]
        if node.type == "string":
            value = _text(node)[1:-1]
            _require(value in self.genres, "类型不属于本次任务。")
            return value
        if node.type == "array":
            values = [self.expression(child, scope) for child in _children(node)]
            _require(len(values) <= len(self.genres))
            return values
        if node.type == "parenthesized_expression":
            return self.expression(_one(node), scope)
        if node.type == "await_expression":
            func, arg = _call(_one(node))
            _require(func.type == "member_expression" and _identifier(_field(func, "object")) == "tools"
                     and _text(_field(func, "property")) == self.tool, "只能 await 当前业务工具。")
            _require(arg.type == "object", "参数必须为 {genre}。")
            prop = _one(arg)
            if prop.type == "shorthand_property_identifier":
                _require(_text(prop) == "genre")
                genre = scope.get("genre")
            else:
                _require(prop.type == "pair" and _text(_field(prop, "key")) in ("genre", '"genre"', "'genre'"))
                genre = self.expression(_field(prop, "value"), scope)
            index = len(self.reports)
            _require(index < len(self.genres) and genre == self.genres[index], "调用类型重复、遗漏或顺序错误。")
            report = self.invoke(genre)
            self.reports.append(report)
            return report
        if node.type == "call_expression":
            func, arg = _call(node)
            _require(_identifier(func) == "summarize", "仅支持 summarize(report)。")
            report = self.expression(arg, scope)
            index = len(self.rows)
            _require(index < len(self.reports) and report is self.reports[index], "必须按顺序逐份提取摘要。")
            row = self.summarize(report)
            self.rows.append(row)
            return row
        raise ProgramError(f"不支持表达式 {node.type}。")

    def statement(self, node, scope, in_loop=False):
        self.tick()
        if node.type == "lexical_declaration":
            declaration = _one(node)
            name = _identifier(_field(declaration, "name"))
            _require(name not in scope and name not in ("tools", "summarize"), "不能覆盖已有变量。")
            scope[name] = self.expression(_field(declaration, "value"), scope)
        elif node.type == "for_in_statement":
            _require(not in_loop and any(c.type == "of" for c in node.children)
                     and any(c.type in ("const", "let") for c in node.children),
                     "只允许单层 for (const genre of genres) 循环。")
            name = _identifier(_field(node, "left"))
            items = self.expression(_field(node, "right"), scope)
            _require(name not in scope and name not in ("tools", "summarize"))
            _require(isinstance(items, (tuple, list)) and tuple(items) == self.genres,
                     "循环必须按任务顺序完整遍历 genres。")
            body = _field(node, "body")
            _require(body.type == "statement_block")
            for value in tuple(items):
                local = {**scope, name: value}
                for stmt in _children(body):
                    self.statement(stmt, local, True)
        elif node.type == "expression_statement":
            func, arg = _call(_one(node))
            _require(func.type == "member_expression" and _text(_field(func, "property")) == "push")
            array = scope.get(_identifier(_field(func, "object")))
            _require(type(array) is list and len(array) < len(self.genres))
            row = self.expression(arg, scope)
            _require(any(row is item for item in self.rows), "仅可追加 summarize 生成的摘要。")
            array.append(row)
        else:
            raise ProgramError(f"不支持语句 {node.type}。")

    def run(self, root):
        scope = {"genres": self.genres}
        statements = _children(root)
        _require(statements and statements[-1].type == "return_statement", "最后必须 return 摘要数组。")
        if len(self.genres) > 1:
            _require(any(n.type == "for_in_statement" for n in statements), "批量任务必须使用 for...of。")
        for statement in statements[:-1]:
            self.statement(statement, scope)
        result = self.expression(_one(statements[-1]), scope)
        _require(type(result) is list and len(result) == len(self.rows) == len(self.genres)
                 and all(a is b for a, b in zip(result, self.rows)), "必须返回每类一行的有序摘要数组。")
        return result


def execute(source, tool, genres, invoke, summarize):
    from tree_sitter import Language, Parser
    from tree_sitter_typescript import language_typescript

    _require(isinstance(source, str) and 0 < len(source.encode()) <= 8192, "程序应在 8 KB 以内。")
    root = Parser(Language(language_typescript())).parse(source.encode()).root_node
    _require(not root.has_error and root.descendant_count <= 500, "程序语法错误或语法树过大。")
    # Preflight executes the identical control flow with opaque handles, never business calls.
    _Interpreter(tool, genres, lambda _: object(), lambda _: object()).run(root)
    return _Interpreter(tool, genres, invoke, summarize).run(root)
