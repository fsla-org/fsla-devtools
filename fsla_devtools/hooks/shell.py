"""THE HOOKS' SHELL READING: a Bash tool call's text as its simple commands, each as its words. Both command hooks
(`no_verify`, `graph_only`) read a command this way, so a word inside a quoted string or a heredoc body is text, not a
command."""
import re

#: heredoc bodies are text, not commands
HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n.*?\n\s*\2(?=\s|$)", re.S)


def commands(text: str) -> list[list[str]]:
    """Each simple command of a shell text as its words: quotes joined, an unquoted `&& || ; | & ( )` or newline ends one."""
    out, words, word, quote, started, i = [], [], "", "", False, 0

    def end_word() -> None:
        nonlocal word, started
        if started:
            words.append(word)
        word, started = "", False

    def end_command() -> None:
        nonlocal words
        end_word()
        if words:
            out.append(words)
        words = []

    while i < len(text):
        c = text[i]
        if quote:
            if c == quote:
                quote = ""
            elif c == "\\" and quote == '"' and i + 1 < len(text):
                i += 1
                word += text[i]
            else:
                word += c
        elif c in "'\"":
            quote, started = c, True
        elif c == "\\" and i + 1 < len(text):
            i += 1
            word, started = word + text[i], True
        elif c in " \t\r":
            end_word()
        elif c in "\n;|&()":
            end_command()
        else:
            word, started = word + c, True
        i += 1
    end_command()
    return out


def base(word: str) -> str:
    """A command word's last path component: `/usr/bin/git` is `git`."""
    return word.rsplit("/", 1)[-1]
