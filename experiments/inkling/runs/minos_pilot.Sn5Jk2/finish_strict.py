"""Classify a recorded malformed assistant message as terminal, without invoking it."""
import pilot as p
from tml_renderers.parse_errors import ParseError
from pathlib import Path
m=Path('ppo300/0016')
req=p.read(m/'0/request.json.gz')
raw=p.read(m/'0/response.json.gz')
prompt,parser,n=p.make_input(req['visible'][2:])
assert req['prompt']==prompt.model_dump(mode='json') and raw['stop_reason']=='stop'
assert not (m/'exchange.json').exists() and not (m.parent/'0017').exists()
try:p.decoded(raw,parser,16)
except ParseError as e:
 assert 'unterminated_content' in str(e)
 p.write(m/'end.json',dict(reason='malformed tool invocation (unterminated content)'))
else:raise AssertionError('expected parse error')
