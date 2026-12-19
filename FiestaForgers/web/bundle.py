"""Bundle the website into ONE self-contained HTML file (no server needed).

    python web/build_data.py && python web/bundle.py   ->  web/dist/medfederate.html
"""
import json
import os

WEB = os.path.dirname(os.path.abspath(__file__))


def read(name):
    with open(os.path.join(WEB, name), encoding="utf-8") as f:
        return f.read()


def bundle():
    html = read("index.html")
    data = json.dumps(json.loads(read("data.json")), separators=(",", ":")).replace("</", "<\\/")
    for name in ("sim.js", "app.js"):
        tag = f'<script src="{name}"></script>'
        assert tag in html, tag
        code = read(name).replace("</script", "<\\/script")
        extra = f'<script type="application/json" id="medfed-data">{data}</script>\n' if name == "sim.js" else ""
        html = html.replace(tag, f"{extra}<script>\n{code}\n</script>")
    os.makedirs(os.path.join(WEB, "dist"), exist_ok=True)
    out = os.path.join(WEB, "dist", "medfederate.html")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(html)
    return out


if __name__ == "__main__":
    p = bundle()
    print(f"wrote {p} ({os.path.getsize(p) / 1024:.1f} KB)")
