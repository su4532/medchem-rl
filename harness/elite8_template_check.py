"""Render actual Qwen wire messages with the pinned official chat template."""
import argparse
import json
from pathlib import Path
from jinja2 import Environment,StrictUndefined,nodes
from jinja2.ext import Extension


class Generation(Extension):
    # Transformers' generation tags mark assistant-token spans, emitting no text.
    # These fresh requests contain only system/user messages.
    tags={'generation'}
    def parse(self,parser):
        next(parser.stream)
        return nodes.Scope(parser.parse_statements(['name:endgeneration'],drop_needle=True))


def render(template,wire):
    def fail(message):raise ValueError(message)
    env=Environment(undefined=StrictUndefined,extensions=[Generation]);env.globals['raise_exception']=fail
    return env.from_string(template).render(messages=wire['messages'],tools=wire['tools'],
        add_generation_prompt=True,enable_thinking=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--template',type=Path,required=True);p.add_argument('--wire',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();wire=json.loads(a.wire.read_text());text=render(a.template.read_text(),wire)
    assert [m['role'] for m in wire['messages']]==['system','user']
    assert all(m['content'].strip() in text for m in wire['messages'])
    a.output.write_text(text)
    print(json.dumps(dict(status='PASS',rendered_characters=len(text),all_message_content_preserved=True)))
