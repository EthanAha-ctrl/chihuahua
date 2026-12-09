# Video transmission list

Ultra low latency video transmission.

| 项 | 结论 |
| --- | --- |
| 划分 | 第一部分为 camera 到 TX，第二部分为 TX 到 RX |
| 第一部分 | IMX577 + Radxa Dragon Q8B |
| 第二部分的终点 | 解码后的帧位于内存，显示不在范围内 |
| 频段 | 2.4 GHz |
| 链路 | Q8B 的 M.2 E Key 槽上的 Wi-Fi 模组（未选定），普通联网，UDP/RTP |
| 码率 | 256 kbps |
| 未采用 | HDZero（不接受外部码流）；RTL8812AU + WFB-ng；Nexmon + WFB-ng（备选，未验证） |
