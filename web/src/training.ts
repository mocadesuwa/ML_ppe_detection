"use strict";

(() => {
  interface Elements {
    training: HTMLElement;
    "curve-run": HTMLSelectElement;
    "curve-metric": HTMLSelectElement;
    "curve-epoch": HTMLInputElement;
    "epoch-reader": HTMLElement;
    "epoch-value": HTMLElement;
    "metric-table": HTMLElement;
    "metric-rows": HTMLElement;
    "baseline-correct": HTMLElement;
    "baseline-detail": HTMLElement;
    "baseline-macro-f1": HTMLElement;
    "baseline-matrix": HTMLTableSectionElement;
    "improved-correct": HTMLElement;
    "improved-detail": HTMLElement;
    "improved-macro-f1": HTMLElement;
    "improved-matrix": HTMLTableSectionElement;
    "retrained-correct": HTMLElement;
    "retrained-detail": HTMLElement;
    "retrained-macro-f1": HTMLElement;
    "retrained-matrix": HTMLTableSectionElement;
    "class-f1": HTMLElement;
    "data-count": HTMLElement;
    "data-note": HTMLElement;
    "data-breakdown": HTMLElement;
    experiments: HTMLElement;
    "data-details": HTMLElement;
    "training-chart": SVGSVGElement;
    "curve-caption": HTMLElement;
    "training-error": HTMLElement;
    "run-scope": HTMLElement;
    "best-label": HTMLElement;
    "curve-first": HTMLElement;
    "curve-best": HTMLElement;
    "curve-last": HTMLElement;
    "curve-legend": HTMLElement;
  }

  interface HistoryRow {
    epoch: number;
    train_loss: number;
    val_loss: number;
    val_top1: number;
  }

  type HistoryField = "train_loss" | "val_loss" | "val_top1";

  interface ClassifierRun {
    id: string;
    title: string;
    training_crops: number;
    validation_crops: number;
    history: HistoryRow[];
  }

  interface SplitCounts {
    wearing_goggles: number;
    not_wearing_goggles: number;
    groups: number;
  }

  interface SchemeData {
    title: string;
    located: number;
    matrix: number[][];
  }

  interface Course300 {
    total_images: number;
    groups: number;
    splits: Record<"train" | "val" | "test", SplitCounts>;
    sources: {
      local_train: number;
      wikimedia_train: number;
      wikimedia_val: number;
      wikimedia_test: number;
    };
    test: {
      images: number;
      wearing_goggles: number;
      not_wearing_goggles: number;
      baseline: SchemeData;
      improved: SchemeData;
      retrained: SchemeData;
    };
  }

  interface TrainingSummary {
    format_version: number;
    classifier_runs: ClassifierRun[];
    course300: Course300;
  }

  function element<K extends keyof Elements>(id: K): Elements[K];
  function element(id: string): HTMLElement;
  function element(id: string): HTMLElement {
    return document.getElementById(id)!;
  }

  const percentage = (value: number) => (value * 100).toFixed(2) + "%";
  const svgNamespace = "http://www.w3.org/2000/svg";
  let summary: TrainingSummary | null = null;

  function svgElement(tag: string, attributes: Record<string, string | number>, text?: string | number) {
    const node = document.createElementNS(svgNamespace, tag);
    for (const [key, value] of Object.entries(attributes)) {
      node.setAttribute(key, String(value));
    }
    if (text !== undefined) {
      node.textContent = String(text);
    }
    return node;
  }

  function describeRun(run: ClassifierRun, loss: boolean) {
    const rows = run.history;
    const best = rows.reduce((previous, row) => {
      const improved = loss
        ? row.val_loss < previous.val_loss
        : row.val_top1 > previous.val_top1;
      return improved ? row : previous;
    });
    const format = (row: HistoryRow) => loss ? row.val_loss.toFixed(4) : percentage(row.val_top1);
    element("run-scope").textContent = `${run.training_crops} 张训练裁片 · ${rows.length} 轮`;
    element("curve-first").textContent = format(rows[0]);
    element("curve-last").textContent = format(rows[rows.length - 1]);
    element("curve-best").textContent = format(best);
    element("best-label").textContent = `${loss ? "最低" : "最高"} · 第 ${best.epoch} 轮`;
    element("curve-caption").textContent = loss
      ? "上方摘要比较验证损失，数值越低越好。训练损失下降时，验证损失仍可能上升。"
      : `Top-1 按最高分选类，以 ${run.validation_crops} 张验证裁片计，每多判对 1 张约提高 ${(100 / run.validation_crops).toFixed(2)} 个百分点。并列最高时标出首次达到的轮次。这里不计入整图定位、拒判和普通眼镜复核。`;
  }

  function drawCurve() {
    if (!summary || element("training").hidden) {
      return;
    }
    const run = summary.classifier_runs.find((item) => item.id === element("curve-run").value)!;
    const loss = element("curve-metric").value === "loss";
    const palette = getComputedStyle(document.documentElement);
    const primary = palette.getPropertyValue("--chart-primary").trim();
    const secondary = palette.getPropertyValue("--chart-secondary").trim();
    const series: Array<[HistoryField, string, string]> = loss
      ? [["train_loss", "训练损失", secondary], ["val_loss", "验证损失", primary]]
      : [["val_top1", "验证 Top-1", primary]];
    const maximum = loss
      ? Math.max(...run.history.flatMap((row) => [row.train_loss, row.val_loss])) * 1.1
      : 1;
    const chart = element("training-chart");
    const slider = element("curve-epoch");
    slider.max = String(run.history.length);
    const selected = run.history[slider.valueAsNumber - 1];
    const values = loss
      ? `训练损失 ${selected.train_loss.toFixed(4)} · 验证损失 ${selected.val_loss.toFixed(4)}`
      : `验证 Top-1 ${percentage(selected.val_top1)}`;
    const reading = `第 ${selected.epoch} 轮 · ${values}`;
    element("epoch-value").textContent = reading;
    slider.setAttribute("aria-valuetext", reading);
    element("epoch-reader").hidden = false;
    const width = Math.max(230, chart.getBoundingClientRect().width);
    chart.setAttribute("viewBox", "0 0 " + width + " 240");
    chart.replaceChildren();
    chart.setAttribute("aria-label", run.title + (loss ? "训练与验证损失" : "验证 Top-1"));
    const x = (epoch: number) => 48 + (epoch - 1) * (width - 68) / Math.max(1, run.history.length - 1);
    const y = (value: number) => 191 - value / maximum * 163;
    for (let tick = 0; tick <= 4; tick++) {
      const value = maximum * tick / 4;
      chart.append(svgElement("line", {
        x1: 48, x2: width - 20, y1: y(value), y2: y(value),
        stroke: palette.getPropertyValue("--chart-grid").trim(), "stroke-width": 1, "stroke-dasharray": "2 4",
      }));
      chart.append(svgElement("text", {
        x: 37, y: y(value) + 4, "text-anchor": "end", class: "chart-label",
      }, loss ? value.toFixed(2) : `${Math.round(value * 100)}%`));
    }
    chart.append(svgElement("line", {
      x1: x(selected.epoch), x2: x(selected.epoch), y1: 20, y2: 191,
      stroke: palette.getPropertyValue("--chart-guide").trim(), "stroke-dasharray": "3 3",
    }));
    for (const [field, title, color] of series) {
      const points = run.history.map((row) => `${x(row.epoch)},${y(row[field])}`).join(" ");
      if (!loss) {
        const first = run.history[0];
        const last = run.history[run.history.length - 1];
        chart.append(svgElement("polygon", {
          points: `${x(first.epoch)},191 ${points} ${x(last.epoch)},191`,
          fill: palette.getPropertyValue("--chart-area").trim(), stroke: "none",
        }));
      }
      chart.append(svgElement("polyline", {points, fill: "none", stroke: color, "stroke-width": 2.5}));
      for (const row of run.history) {
        const active = row === selected;
        const dot = svgElement("circle", {
          cx: x(row.epoch), cy: y(row[field]), r: active ? 5 : 3, fill: color,
          stroke: active ? palette.getPropertyValue("--surface").trim() : "none", "stroke-width": 1.5,
        });
        const value = loss ? row[field].toFixed(4) : percentage(row[field]);
        dot.append(svgElement("title", {}, `第${row.epoch}轮 · ${title} ${value}`));
        chart.append(dot);
      }
    }
    const labelStep = Math.ceil(run.history.length / (width < 360 ? 4 : 6));
    for (const row of run.history) {
      if (row.epoch !== 1 && row.epoch % labelStep !== 0 && row.epoch !== run.history.length) {
        continue;
      }
      chart.append(svgElement("text", {
        x: x(row.epoch), y: 211, "text-anchor": "middle", class: "chart-label",
      }, row.epoch));
    }
    chart.append(svgElement("text", {
      x: width / 2, y: 231, "text-anchor": "middle", class: "chart-label",
    }, "训练轮次 / epoch"));
    describeRun(run, loss);
    const legend = element("curve-legend");
    legend.replaceChildren();
    for (const [, title, color] of series) {
      const label = document.createElement("span");
      label.textContent = title;
      label.style.setProperty("--series", color);
      legend.append(label);
    }
  }

  interface SchemeMetrics {
    scheme: SchemeData;
    total: number;
    correct: number;
    located: number;
    locatedRate: number;
    postLocated: number;
    abstained: number;
    decided: number;
    wrong: number;
    errorsDecided: number;
    wearingCorrect: number;
    notWearingCorrect: number;
    wearingTotal: number;
    notWearingTotal: number;
    wearingRecall: number;
    falseAlarm: number;
    falseAlarmRate: number;
    wearingF1: number;
    notWearingF1: number;
    macroF1: number;
  }

  function renderScheme(scheme: SchemeData, body: HTMLTableSectionElement): SchemeMetrics {
    const matrix = scheme.matrix;
    body.replaceChildren();
    const scores = ["佩戴", "未佩戴"].map((label, index) => {
      const row = body.insertRow();
      const heading = document.createElement("th");
      heading.scope = "row";
      heading.textContent = label;
      row.append(heading);
      matrix[index].forEach((count, column) => {
        const cell = row.insertCell();
        cell.textContent = String(count);
        if (index === column) {
          cell.className = "correct";
        }
      });
      // F1 = 2 TP / (actual + predicted). Abstentions count only toward actual.
      const actual = matrix[index].reduce((sum, count) => sum + count, 0);
      const predicted = matrix[0][index] + matrix[1][index];
      return 2 * matrix[index][index] / (actual + predicted);
    });
    const total = matrix.flat().reduce((sum, count) => sum + count, 0);
    const correct = matrix[0][0] + matrix[1][1];
    const wearingTotal = matrix[0].reduce((sum, count) => sum + count, 0);
    const notWearingTotal = matrix[1].reduce((sum, count) => sum + count, 0);
    const abstained = matrix[0][2] + matrix[1][2];
    const wrong = matrix[0][1] + matrix[1][0];
    const decided = total - abstained;
    const falseAlarm = matrix[1][0];
    return {
      scheme,
      total,
      correct,
      located: scheme.located,
      locatedRate: scheme.located / total,
      postLocated: correct / scheme.located,
      abstained,
      decided,
      wrong,
      errorsDecided: wrong / decided,
      wearingCorrect: matrix[0][0],
      notWearingCorrect: matrix[1][1],
      wearingTotal,
      notWearingTotal,
      wearingRecall: matrix[0][0] / wearingTotal,
      falseAlarm,
      falseAlarmRate: falseAlarm / notWearingTotal,
      wearingF1: scores[0],
      notWearingF1: scores[1],
      macroF1: (scores[0] + scores[1]) / 2,
    };
  }

  function renderCourse300({course300: course}: TrainingSummary) {
    const test = course.test;
    const baseline = renderScheme(test.baseline, element("baseline-matrix"));
    const improved = renderScheme(test.improved, element("improved-matrix"));
    const retrained = renderScheme(test.retrained, element("retrained-matrix"));
    const detail = (metrics: SchemeMetrics) =>
      `准确率 ${percentage(metrics.correct / metrics.total)} · ` +
      `Macro F1 ${percentage(metrics.macroF1)} · ` +
      `佩戴召回 ${percentage(metrics.wearingRecall)}`;
    element("baseline-correct").textContent = `${baseline.correct}/${baseline.total}`;
    element("baseline-detail").textContent = detail(baseline);
    element("improved-correct").textContent = `${improved.correct}/${improved.total}`;
    element("improved-detail").textContent = detail(improved);
    element("retrained-correct").textContent = `${retrained.correct}/${retrained.total}`;
    element("retrained-detail").textContent = detail(retrained);
    element("baseline-macro-f1").textContent = percentage(baseline.macroF1);
    element("improved-macro-f1").textContent = percentage(improved.macroF1);
    element("retrained-macro-f1").textContent = percentage(retrained.macroF1);
    element("class-f1").textContent =
      `各类 F1：${test.baseline.title} 佩戴 ${percentage(baseline.wearingF1)} · ` +
      `未佩戴 ${percentage(baseline.notWearingF1)}；` +
      `${test.improved.title} 佩戴 ${percentage(improved.wearingF1)} · ` +
      `未佩戴 ${percentage(improved.notWearingF1)}；` +
      `${test.retrained.title} 佩戴 ${percentage(retrained.wearingF1)} · ` +
      `未佩戴 ${percentage(retrained.notWearingF1)}。`;

    const metricRows: Array<[string, (metrics: SchemeMetrics) => string]> = [
      ["返回单脸框（定位）", (m) => `${m.located}/${m.total}（${percentage(m.locatedRate)}）`],
      ["定位后判对", (m) => `${m.correct}/${m.located}（${percentage(m.postLocated)}）`],
      ["端到端准确率", (m) => `${m.correct}/${m.total}（${percentage(m.correct / m.total)}）`],
      ["Macro F1", (m) => percentage(m.macroF1)],
      ["佩戴召回", (m) => `${m.wearingCorrect}/${m.wearingTotal}（${percentage(m.wearingRecall)}）`],
      ["未佩戴误报为佩戴", (m) => `${m.falseAlarm}/${m.notWearingTotal}（${percentage(m.falseAlarmRate)}）`],
      ["拒判", (m) => `${m.abstained}/${m.total}（${percentage(m.abstained / m.total)}）`],
      ["已作出判断中的错误", (m) => `${m.wrong}/${m.decided}（${percentage(m.errorsDecided)}）`],
    ];
    const rows = element("metric-rows");
    rows.replaceChildren();
    for (const [label, format] of metricRows) {
      const row = document.createElement("tr");
      const name = document.createElement("td");
      name.textContent = label;
      const baseCell = document.createElement("td");
      baseCell.textContent = format(baseline);
      const improvedCell = document.createElement("td");
      improvedCell.textContent = format(improved);
      const retrainedCell = document.createElement("td");
      retrainedCell.textContent = format(retrained);
      row.append(name, baseCell, improvedCell, retrainedCell);
      rows.append(row);
    }

    const splitNames: Record<"train" | "val" | "test", string> = {
      train: "训练集",
      val: "验证集",
      test: "测试集",
    };
    let wearingTotal = 0;
    let notWearingTotal = 0;
    for (const name of ["train", "val", "test"] as const) {
      const item = course.splits[name];
      const total = item.wearing_goggles + item.not_wearing_goggles;
      wearingTotal += item.wearing_goggles;
      notWearingTotal += item.not_wearing_goggles;
      const box = document.createElement("p");
      const title = document.createElement("strong");
      title.textContent = `${splitNames[name]} · ${total} 张`;
      const bar = document.createElement("span");
      bar.className = "split-bar";
      bar.setAttribute("aria-hidden", "true");
      bar.style.setProperty("--wearing", percentage(item.wearing_goggles / total));
      const detailRow = document.createElement("span");
      detailRow.className = "split-labels";
      const wearing = document.createElement("span");
      wearing.textContent = `佩戴 ${item.wearing_goggles}`;
      const missing = document.createElement("span");
      missing.textContent = `未佩戴 ${item.not_wearing_goggles}`;
      detailRow.append(wearing, missing);
      box.append(title, bar, detailRow);
      element("data-breakdown").append(box);
    }
    const wikimediaTotal =
      course.sources.wikimedia_train + course.sources.wikimedia_val + course.sources.wikimedia_test;
    element("data-count").textContent =
      `${course.total_images} 张 · 佩戴 ${wearingTotal} / 未佩戴 ${notWearingTotal}`;
    element("data-note").textContent =
      `共 ${course.groups} 个来源分组：训练 ${course.splits.train.groups}、` +
      `验证 ${course.splits.val.groups}、测试 ${course.splits.test.groups}，` +
      `各划分组名与文件 SHA-256 无交集。本机原库 ${course.sources.local_train} 张仅进入训练集；` +
      `新增 Wikimedia Commons ${wikimediaTotal} 张（训练 ${course.sources.wikimedia_train}、` +
      `验证 ${course.sources.wikimedia_val}、测试 ${course.sources.wikimedia_test}）。` +
      `新训练版使用训练集和验证集（200 / 43 张眼周裁片），45 张测试集仍只用于最终评估；` +
      `标签未经第二位标注者复核。`;
  }

  function renderSummary(data: TrainingSummary) {
    if (data.format_version !== 3) {
      throw new Error("训练摘要版本不匹配");
    }
    renderCourse300(data);
    for (const run of data.classifier_runs) {
      const option = document.createElement("option");
      option.value = run.id;
      option.textContent = run.title;
      element("curve-run").append(option);
    }
    summary = data;
    drawCurve();
  }

  const panelButtons = document.querySelectorAll<HTMLButtonElement>(".support-toggle");
  for (const button of panelButtons) {
    button.addEventListener("click", () => {
      const expand = button.getAttribute("aria-expanded") !== "true";
      for (const otherButton of panelButtons) {
        const active = otherButton === button && expand;
        const panel = element(String(otherButton.getAttribute("aria-controls")));
        otherButton.setAttribute("aria-expanded", String(active));
        panel.hidden = !active;
      }
      drawCurve();
    });
  }

  const table = element("metric-table");
  const tableObserver = new ResizeObserver(() => {
    table.tabIndex = table.scrollWidth > table.clientWidth ? 0 : -1;
  });
  tableObserver.observe(table);
  tableObserver.observe(element("metric-rows"));

  element("curve-epoch").addEventListener("input", drawCurve);
  element("curve-run").addEventListener("change", drawCurve);
  element("curve-metric").addEventListener("change", drawCurve);
  document.addEventListener("goggles-themechange", drawCurve);
  window.addEventListener("resize", drawCurve);
  fetch("/training-summary.json")
    .then((response) => {
      if (!response.ok) {
        throw new Error("训练摘要未就绪");
      }
      return response.json() as Promise<TrainingSummary>;
    })
    .then(renderSummary)
    .catch(() => {
      element("training-error").textContent = "训练记录暂时无法读取，请检查应用文件是否完整。识别服务状态见页面右上角。";
      element("training-error").hidden = false;
    });
})();
