// Сводка фактических сечений для сравнения с размерами КОМПАС.
import { FileBlob, SpreadsheetFile, Workbook } from "@oai/artifact-tool";
import fs from "node:fs/promises";
import assert from "node:assert/strict";

const [input, output, preview] = process.argv.slice(2);
const records = JSON.parse(await fs.readFile(input, "utf8"));
const fields = [
  "Венец", "Доля расхода, %", "Z", "R на выходе, мм", "Угол входа, °",
  "Угол выхода, °", "Установка CDW, °", "Хорда CDW, мм", "Осевая ширина, мм",
  "Шаг, мм", "F, мм²", "Dmax, мм", "X центра, % bа", "Затылочный угол, °",
];
const data = records.map((row) => fields.map((key) => row[key]));
assert.equal(data.length, 20);
assert.ok(data.every((row) => row[0] && row.slice(1).every(Number.isFinite)));
const wb = Workbook.create({ defaultFont: "Helvetica Neue" });
const sheet = wb.worksheets.add("H16-49");
const area = "A1:N21";
const range = sheet.getRange(area);
range.values = [fields, ...data];
const table = sheet.tables.add(area, true, "BladeProfiles");
table.style = "TableStyleLight1";
table.showFilterButton = true;
range.format.font = { name: "Helvetica Neue", size: 10, color: "#142D3B" };
range.format.columnWidth = 15;
range.format.rowHeight = 21;
range.format.verticalAlignment = "center";
sheet.getRange("A1:A21").format.columnWidth = 11;
sheet.getRange("C1:C21").format.columnWidth = 8;
sheet.getRange("G1:I21").format.columnWidth = 17;
sheet.getRange("N1:N21").format.columnWidth = 18;
sheet.getRange("D2:N21").setNumberFormat("0.000");
sheet.getRange("B2:C21").setNumberFormat("0");
for (let i = 0; i < data.length; i++) {
  const row = i + 2;
  const cells = sheet.getRange("A" + row + ":N" + row);
  cells.format.fill = i % 2 ? "#F0F6F7" : "#FFFFFF";
  if (i % 5 === 0) cells.format.borders = { top: {style: "thin", color: "#609BA0"} };
  if (data[i][13] > 15 || data[i][13] < 5) {
    sheet.getRange("N" + row).format.fill = "#FFEDD0";
  }
}
const head = sheet.getRange("A1:N1");
head.format.rowHeight = 40;
head.format.fill = "#135660";
head.format.font = { name: "Helvetica Neue", size: 10, bold: true, color: "#FFFFFF" };
head.format.wrapText = true;
head.format.horizontalAlignment = "center";
sheet.freezePanes.freezeRows(1);
sheet.freezePanes.freezeColumns(2);
wb.recalculate();
await (await SpreadsheetFile.exportXlsx(wb)).save(output);
const check = await SpreadsheetFile.importXlsx(await FileBlob.load(output));
const saved = check.worksheets.getItem("H16-49").getRange(area).values;
assert.deepEqual(saved[0], fields);
for (const [i, row] of data.entries()) {
  assert.equal(saved[i + 1][0], row[0]);
  assert.ok(row.slice(1).every((v, j) => Math.abs(v - saved[i + 1][j + 1]) < 1e-9));
}
if (preview) {
  const summary = await check.inspect({ kind: "table", range: "H16-49!" + area, include: "values,formulas", tableMaxRows: 3, tableMaxCols: 4 });
  console.log(summary.ndjson);
  const errors = await check.inspect({kind: "match", searchTerm: "#REF!|#DIV/0!|#VALUE!|#N/A|#NAME\\?|#NUM!|#NULL!", options: { useRegex: true, maxResults: 5 }});
  console.log(errors.ndjson);
  const image = await check.render({sheetName: "H16-49", range: area, scale: 0.9, format: "png"});
  await fs.writeFile(preview, new Uint8Array(await image.arrayBuffer()));
}
