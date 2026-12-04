"""GPT 示例的语料准备:把下载好的五个文本文件(柏拉图、亚里士多德的英译本)整理成一份训练文本。

这个脚本不联网。先照 README 里讲 GPT 的部分给的 curl 命令,把五个文件从 MIT 的 Internet Classics Archive
下载到一个空目录(比如 data/philosophy_raw/),再运行:

    python3 -I examples/prepare_philosophy.py data/philosophy_raw data/philosophy.txt

加 -I 的原因和 MNIST 示例(mnist_mlp.py)一样:要读的是下载来的文件。做三件事:
  1. 去掉网站加的页眉和末尾的版权声明,以及《理想国》前面译者 Jowett 自己写的导言,只留正文。
  2. 去掉卷与卷之间的横线,把多余的空行压成一个。
  3. 排版:先放每部作品的前 90%,再放每部作品的最后 10%。tiny_gpt.py 把文件末尾连续的 10% 当验证集,
     这样验证集里每部作品都有一段,而不是整个落在最后一部作品上。
译文都是 1908 年或更早出版的,在美国属于公有领域;网站对自己的排版声明了版权,所以语料不放进仓库。
"""
import os
import re
import sys

raw_dir, out_path = sys.argv[1], sys.argv[2]
WORKS = [("plato_republic.txt", "THE REPUBLIC", "Plato"), ("plato_laws.txt", "LAWS", "Plato"),
         ("aristotle_nicomachaen.txt", "NICOMACHEAN ETHICS", "Aristotle"),
         ("aristotle_metaphysics.txt", "METAPHYSICS", "Aristotle"), ("aristotle_poetics.txt", "POETICS", "Aristotle")]
RULE = re.compile(r"^-{20,}\s*$", re.M)   # 网站用一整行横线分隔页眉、各卷和页脚

heads, tails = [], []
for name, title, author in WORKS:
    with open(os.path.join(raw_dir, name), encoding="ascii") as f:   # 这些文件是纯 ASCII;不是就报错,不猜编码
        text = f.read().replace("\r\n", "\n")
    rules = list(RULE.finditer(text))
    footer = text.rfind("Copyright statement:")
    if not rules or footer < 0:
        sys.exit(f"{name} 的格式和预期不一样(找不到页眉横线或版权声明),没有处理")
    last_rule = max(m.start() for m in rules if m.start() < footer)
    body = text[rules[0].end():last_rule]                            # 第一条横线之后、版权声明前那条横线之前
    if title == "THE REPUBLIC":
        body = body[body.index("\nBOOK I\n"):]                       # 去掉译者的导言
    body = RULE.sub("", body)
    body = re.sub(r"[ \t]+\n", "\n", body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip() + "\n"
    body = f"{title}\nBy {author}\n\n" + body
    cut = body.rfind("\n\n", 0, int(len(body) * 0.9)) + 2            # 在 90% 附近的段落分界处切开
    heads.append(body[:cut])
    tails.append(body[cut:])
    print(f"{name}:{len(body):,} 个字符,留出最后 {len(body[cut:]) / len(body):.1%}")

corpus = "\n".join(heads) + "\n" + "\n".join(tails)
with open(out_path, "w", encoding="ascii") as f:
    f.write(corpus)
print(f"写入 {out_path}:{len(corpus):,} 个字符,{len(set(corpus))} 种")
