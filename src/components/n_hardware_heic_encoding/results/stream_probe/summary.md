| 配置 | Prepend SPS and PPS to IDR | Video GOP Size | 码率模式 | 参数集出现位置 | 帧型序列 | 每帧 slice 数 | 码流字节数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0 | 59（默认） | VBR（默认） | 仅码流开头 | I P P P P P P P P P P P | 2 | 594 441 |
| B | 0 | 4 | VBR（默认） | 仅码流开头 | I P P P P I P P P P I P | 2 | 620 211 |
| C | 1 | 4 | VBR（默认） | 每个 IDR 前 | I P P P P I P P P P I P | 2 | 620 377 |
| D | 0 | 1 | VBR（默认） | 仅码流开头 | I P I P I P I P I P I P | 2 | 652 238 |
| E | 1 | 1 | VBR（默认） | 每个 IDR 前 | I P I P I P I P I P I P | 2 | 652 653 |
| F | 1 | 1 | CQ，`Constant Quality` = 90 | 每个 IDR 前 | I P I P I P I P I P I P | 2 | 1 099 423 |
| G | 1 | 0 | VBR（默认） | 每个 IDR 前 | 12 个 IDR | 2 | 503 332 |
| H | 1 | 0 | CQ，`Constant Quality` = 90 | 每个 IDR 前 | 12 个 IDR | 2 | 985 604 |
