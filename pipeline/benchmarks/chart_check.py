"""Check chart-data extraction independently of the prose-caption task."""
import argparse
import json
from pathlib import Path


def check(text):
    data = json.loads(text)
    expected = {"East":12,"North":27,"West":18}
    matches = dict.fromkeys(expected, False)

    def visit(node, path):
        if isinstance(node,dict):
            for key,value in node.items():
                visit(value,(*path,key))
        elif isinstance(node,list):
            for value in node:
                visit(value,path)
        elif isinstance(node,str):
            for name,num in expected.items():
                if name in path and node.strip() == str(num):
                    matches[name] = True

    visit(data.get("values"),())
    return {"schema": set(data)=={"title","source","x_title","y_title","values"},"pairs":matches}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path,help="Chart task's raw JSON")
    result=check(p.parse_args().output.read_text(encoding="utf-8"))
    print(json.dumps(result,indent=2))
    raise SystemExit(0 if result["schema"] and all(result["pairs"].values()) else 1)
