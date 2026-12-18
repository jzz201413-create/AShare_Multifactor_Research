# Migration note
Source: C:\Users\却下水晶帘\Desktop\AKShare_Quant
Target: C:\Users\却下水晶帘\Desktop\AShare_Multifactor_Research
Time: 2026-12-19 00:52:35

本次采用复制迁移；源项目不会被删除或修改。目标端同名文件保留，不覆盖。
Data -> data/market_data
Database -> data/database
Research -> experiment/_legacy_research
Utils -> src/ashare_research/utils_legacy
Core -> src/ashare_research/core_legacy
legacy -> archive/legacy
Tests -> tests/legacy
Qlib_Data_Info -> docs/qlib_data_info
根目录数据管线脚本 -> src/ashare_research/pipeline_legacy
股票池及沪深300历史成分文件 -> configs/universe

注意：脚本不自动修改 Python import、绝对路径、Qlib provider 路径或配置值。
迁移完成后需要单独进行路径重构和运行测试。
