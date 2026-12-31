"""apply_internal_switch.py <main.tex> [off]: add the \\ifinternal switch, the TODO block and the internal results section. Idempotent."""
import sys
p = sys.argv[1]; s = open(p).read()
if "\\newif\\ifinternal" not in s:
    a = next(l for l in s.split("\n") if l.startswith("\\newcommand{\\done}"))
    s = s.replace(a, a + """

% Internal material for co-authors (TODO list, results not in the paper). Set \\internalfalse to hide all of it.
\\newif\\ifinternal
\\internaltrue
\\usepackage[normalem]{ulem}
\\newcommand{\\doneitem}[1]{\\item[\\textcolor{gray}{\\done}] \\textcolor{gray}{\\sout{#1}}}""", 1)
    k = "\n\\section{Introduction}"; assert s.count(k) == 1
    s = s.replace(k, "\n\\ifinternal\\input{internal/todo}\\fi\n" + k)
    k = "\n\\end{document}"; assert s.count(k) == 1
    s = s.replace(k, "\n\\ifinternal\\input{internal/results}\\fi\n" + k)
if len(sys.argv) > 2: s = s.replace("\\internaltrue", "\\internalfalse")
open(p, "w").write(s)
