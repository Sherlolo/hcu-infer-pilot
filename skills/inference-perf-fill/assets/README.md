# Excel 模板和离线依赖

`performance.xlsx` 是空白母版，含总表和横版明细的样式、表头、数据验证与单卡公式。字段及行号见[格位说明](../reference/cells.md)。导出器从母版生成新文件，原始测量数据留在用户的结果目录。

`excel-deps.zip` 用于没有 Excel 依赖且无法联网安装的推理环境。导出器优先使用当前 Python 环境中的库。缺少任一依赖时，直接从相邻的 ZIP 导入纯 Python 源码，无需解压或修改服务镜像。包内保留了第三方元数据与许可文件。

| 依赖 | ZIP 中的许可文件 |
| --- | --- |
| openpyxl 3.1.5 | `openpyxl-3.1.5.dist-info/LICENCE.rst` |
| et_xmlfile 2.0.0 | `et_xmlfile-2.0.0.dist-info/LICENCE.rst` 和 `et_xmlfile-2.0.0.dist-info/LICENCE.python` |

在本目录运行 `sha256sum performance.xlsx excel-deps.zip` 可以核对文件。

```text
ae56b3d13edffa9bf3fa244f4d9897d6fa821b18f2388d3c392d6318e9349580  performance.xlsx
bf4036d7c632adbc290992ee297eb0f84bdbabfc3e1e96d16787a2c50cb3fee0  excel-deps.zip
```
