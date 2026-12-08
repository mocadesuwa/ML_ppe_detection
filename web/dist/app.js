"use strict";
(() => {
    function element(id) {
        return document.getElementById(id);
    }
    const acceptedTypes = new Set([
        "image/jpeg", "image/png", "image/bmp", "image/x-ms-bmp", "image/webp",
    ]);
    // Pages opened through a proxy or public address upload to a remote server.
    const loopbackHosts = new Set(["127.0.0.1", "localhost", "::1", "[::1]"]);
    const externalEntry = !loopbackHosts.has(location.hostname);
    let file = null;
    let previewURL = null;
    let resultURL = null;
    let controller = null;
    let requestId = 0;
    let selectionId = 0;
    let busy = false;
    let reading = false;
    let connecting = false;
    let metadataReady = false;
    let serviceName = "识别服务";
    let connectionError = false;
    let maxUploadBytes = 8 * 1024 * 1024;
    function updateControls() {
        element("predict").disabled = !file || !metadataReady || busy || reading || connecting;
        element("predict-text").textContent = busy
            ? "识别中…"
            : reading ? "正在读取…" : "开始识别";
        element("predict").dataset.mode = busy || reading ? "busy" : "idle";
        element("model").disabled = !metadataReady || busy || connecting;
        element("reconnect").disabled = busy || connecting;
        element("reconnect").textContent = connecting ? "正在连接…" : "重新连接";
        element("result-zone").setAttribute("aria-busy", String(busy || reading));
    }
    function setConnection(online, message) {
        element("connection").textContent = message;
        element("connection").className = "connection " + (online ? "connected" : "disconnected");
        element("reconnect").hidden = online;
    }
    function setResultState(state) {
        element("result-zone").dataset.state = state;
    }
    function setResultTone(tone) {
        element("result-state").dataset.tone = tone;
    }
    function clearResult() {
        element("error").hidden = true;
        setResultState(file ? "ready" : "empty");
        setResultTone("idle");
        element("result-state").textContent = file ? "图片就绪" : "等待图片";
        element("result-title").textContent = file ? "图片已就绪" : "等待一张照片";
        element("result-description").textContent = file
            ? "点击“开始识别”查看模型判断。"
            : "上传图片后点击“开始识别”，判断会显示在这里。";
        for (const prefix of ["wearing", "not-wearing"]) {
            element(prefix + "-score").textContent = "—";
            element(prefix + "-bar").style.width = "0%";
            element(prefix + "-bar").classList.remove("is-selected");
            element(prefix + "-bar").setAttribute("aria-valuenow", "0");
        }
        element("scores").hidden = false;
        element("scores").classList.add("is-pending");
        element("score-note").hidden = true;
        element("result-meta").hidden = true;
        element("known-note").hidden = true;
        element("result-footer").hidden = true;
        element("download").hidden = true;
        element("download").removeAttribute("href");
        if (resultURL) {
            URL.revokeObjectURL(resultURL);
            resultURL = null;
        }
    }
    function showError(message) {
        element("error").textContent = message;
        element("error").hidden = false;
    }
    function cancelRequest() {
        requestId += 1;
        if (controller) {
            controller.abort();
            controller = null;
        }
        busy = false;
    }
    async function setFile(nextFile) {
        const current = ++selectionId;
        reading = false;
        if (!nextFile) {
            cancelRequest();
            file = null;
            connectionError = false;
            element("preview").removeAttribute("src");
            element("result-thumb").removeAttribute("src");
            element("result-thumb").hidden = true;
            if (previewURL) {
                URL.revokeObjectURL(previewURL);
                previewURL = null;
            }
            element("image-preview").hidden = true;
            element("empty-preview").hidden = false;
            element("dropzone").dataset.mode = "empty";
            clearResult();
            updateControls();
            return;
        }
        const supported = acceptedTypes.has(nextFile.type)
            || /\.(jpe?g|png|bmp|webp)$/i.test(nextFile.name);
        if (!supported || nextFile.size === 0) {
            showError("请选择完整的静态 JPG、PNG、BMP 或 WebP 照片。");
            updateControls();
            return;
        }
        if (nextFile.size > maxUploadBytes) {
            showError("图片超过上传上限，请先将图片缩小至 8 MiB 以内。");
            updateControls();
            return;
        }
        reading = true;
        element("error").hidden = true;
        updateControls();
        const candidateURL = URL.createObjectURL(nextFile);
        const candidate = new Image();
        candidate.src = candidateURL;
        try {
            await candidate.decode();
            if (current !== selectionId) {
                return;
            }
            cancelRequest();
            connectionError = false;
            if (previewURL) {
                URL.revokeObjectURL(previewURL);
            }
            previewURL = candidateURL;
            file = nextFile;
            const preview = element("preview");
            preview.src = previewURL;
            preview.width = candidate.naturalWidth;
            preview.height = candidate.naturalHeight;
            element("result-thumb").src = previewURL;
            element("result-thumb").hidden = false;
            element("filename").textContent = file.name;
            element("file-details").textContent = candidate.naturalWidth + " × "
                + candidate.naturalHeight + " px · " + (file.size / 1024).toFixed(1) + " KiB";
            element("image-preview").hidden = false;
            element("empty-preview").hidden = true;
            element("dropzone").dataset.mode = "filled";
            clearResult();
        }
        catch {
            if (current === selectionId) {
                showError("图片无法预览，请检查文件是否完整，或重新导出为静态图片。");
            }
        }
        finally {
            if (previewURL !== candidateURL) {
                URL.revokeObjectURL(candidateURL);
            }
            if (current === selectionId) {
                reading = false;
                updateControls();
            }
        }
    }
    function updateModelNote() {
        element("model-note").textContent = element("model").selectedOptions[0]?.dataset.note || "";
    }
    function renderResult(result) {
        if (!["wearing_goggles", "not_wearing_goggles", "unable_to_determine"].includes(result.label)) {
            throw new Error("模型返回的类别不符合当前任务，请联系服务运行者。");
        }
        const reasons = {
            no_reliable_face: "未找到可靠的人脸，请换一张清晰的单人照片。",
            multiple_faces: "检测到多张脸，请仅保留一个人。",
            yolo_low_confidence: "已找到人脸，护目镜分类分数不足，暂时无法判断。",
            yolo_classified: "已找到人脸，并完成护目镜佩戴分类。",
            unreliable_eye_positions: "双眼位置不清楚，请换一张眼部清晰的照片。",
            conflicting_eye_evidence: "眼部检测结果冲突，无法判断。",
            goggles_box_contains_only_one_eye: "只检出一只眼被护目镜框覆盖。",
            insufficient_eye_evidence: "眼区定位成功，但缺少足够的护目镜检测证据。",
            goggles_box_contains_both_eyes: "护目镜检测框覆盖双眼。",
            goggles_box_above_eye_line: "护目镜检测框位于眼线上方。",
            goggles_box_outside_both_eyes: "双眼均在护目镜检测框之外。",
            no_goggles_detected: "已定位双眼，未检出护目镜。",
            no_goggles_box_contains_both_eyes: "检测到覆盖双眼的未佩戴区域。",
        };
        const wearing = result.label === "wearing_goggles";
        const uncertain = result.label === "unable_to_determine";
        setResultState(uncertain ? "uncertain" : wearing ? "positive" : "negative");
        setResultTone(wearing ? "ok" : "warn");
        element("result-state").textContent = uncertain ? "证据不足" : "识别完成";
        element("result-title").textContent = uncertain
            ? "无法判断" : wearing ? "已佩戴护目镜" : "未佩戴护目镜";
        const description = result.reason
            ? reasons[result.reason] ?? "请查看识别结果中的判定原因。" : file.name;
        if (result.decision_source === "baseline") {
            element("result-description").textContent = "位置证据不足，结果来自原基线对自动裁剪头像的判断。";
        }
        else if (result.decision_source === "position") {
            element("result-description").textContent = "位置判定。" + description;
        }
        else {
            element("result-description").textContent = uncertain
                ? description + " 也可改用头像基线，提交单人头部裁剪图。" : description;
        }
        const probabilities = result.probabilities;
        element("scores").hidden = !probabilities;
        element("scores").classList.remove("is-pending");
        element("score-note").hidden = !probabilities;
        if (probabilities) {
            for (const [prefix, key] of [
                ["wearing", "wearing_goggles"],
                ["not-wearing", "not_wearing_goggles"],
            ]) {
                const percent = probabilities[key] * 100;
                element(prefix + "-score").textContent = percent.toFixed(1) + "%";
                element(prefix + "-bar").style.width = percent + "%";
                element(prefix + "-bar").classList.toggle("is-selected", result.label === key);
                element(prefix + "-bar").setAttribute("aria-valuenow", percent.toFixed(1));
            }
        }
        element("dimensions").textContent = result.image_size.width + " × "
            + result.image_size.height + " px";
        element("timing").textContent = "本次耗时 " + (result.elapsed_ms / 1000).toFixed(2)
            + " 秒 · " + result.device;
        element("result-meta").hidden = false;
        const names = { train: "训练集", val: "验证集", test: "测试集" };
        if (result.known_splits) {
            element("known-note").textContent = result.known_splits.length
                ? "这张图与已登记头像完全重复：" + result.known_splits
                    .map((name) => names[name] || name).join("、") + "。它不属于独立新图。"
                : "未匹配到已登记头像的相同字节或像素；这不保证图像来源独立。";
        }
        element("known-note").hidden = !result.known_splits;
        element("result-footer").hidden = false;
        resultURL = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], { type: "application/json" }));
        element("download").href = resultURL;
        element("download").hidden = false;
    }
    async function predict() {
        if (!file || !metadataReady || busy || reading || connecting) {
            return;
        }
        const current = ++requestId;
        controller = new AbortController();
        busy = true;
        connectionError = false;
        clearResult();
        setResultState("busy");
        setResultTone("busy");
        element("scores").hidden = true;
        element("result-state").textContent = "识别中";
        element("result-title").textContent = "模型正在查看照片";
        element("result-description").textContent = "首次识别需要加载模型，可能稍慢。请保持页面打开。";
        updateControls();
        let receivedResponse = false;
        try {
            const response = await fetch("/api/predict", {
                method: "POST",
                headers: {
                    "Content-Type": file.type || "application/octet-stream",
                    "X-Model-Id": element("model").value,
                },
                body: file,
                signal: controller.signal,
            });
            receivedResponse = true;
            const result = (await response.json());
            if (current !== requestId) {
                return;
            }
            setConnection(true, serviceName + "已连接");
            if (!response.ok) {
                throw new Error(result.error || "识别失败，请稍后再试。");
            }
            renderResult(result);
        }
        catch (error) {
            const failure = error;
            if (current === requestId && failure.name !== "AbortError") {
                clearResult();
                connectionError = !receivedResponse && error instanceof TypeError;
                const message = connectionError
                    ? "无法连接识别服务。请确认服务已启动，再点“开始识别”重试。"
                    : error instanceof SyntaxError
                        ? "服务返回内容无法读取，请重新连接后再试。"
                        : failure.message || "本次识别失败，请稍后再试。";
                setResultState("error");
                setResultTone("danger");
                element("scores").hidden = true;
                element("score-note").hidden = true;
                element("result-state").textContent = "未完成";
                element("result-title").textContent = "本次未完成识别";
                element("result-description").textContent = message;
                if (connectionError) {
                    setConnection(false, serviceName + "连接中断");
                }
            }
        }
        finally {
            if (current === requestId) {
                busy = false;
                controller = null;
                updateControls();
            }
        }
    }
    async function connect() {
        if (connecting || busy) {
            return;
        }
        connecting = true;
        element("connection").textContent = "正在连接识别服务";
        element("connection").className = "connection";
        updateControls();
        const timeoutController = new AbortController();
        const timeout = setTimeout(() => timeoutController.abort(), 10000);
        try {
            const response = await fetch("/api/models", { signal: timeoutController.signal });
            if (!response.ok) {
                throw new Error("服务未就绪");
            }
            const metadata = (await response.json());
            if (!Array.isArray(metadata.models) || !metadata.models.length) {
                throw new Error("服务没有提供可用模型");
            }
            const previousModel = element("model").value;
            const options = metadata.models.map((model) => {
                const option = document.createElement("option");
                option.value = model.id;
                option.textContent = model.name + " · " + model.run_name;
                option.dataset.note = model.note;
                return option;
            });
            element("model").replaceChildren(...options);
            if (metadata.models.some((model) => model.id === previousModel)) {
                element("model").value = previousModel;
            }
            else if (metadataReady) {
                cancelRequest();
                clearResult();
            }
            serviceName = metadata.server_preview || externalEntry ? "服务器" : "本机服务";
            element("processing-note").textContent = metadata.server_preview
                ? "点击识别后，图片将上传至服务器，在内存中处理"
                : externalEntry
                    ? "通过外部页面访问，图片会上传到这台服务器，在内存中处理"
                    : "图片仅在本机处理";
            metadataReady = true;
            maxUploadBytes = metadata.max_upload_bytes || maxUploadBytes;
            updateModelNote();
            setConnection(true, serviceName + "已连接");
            if (connectionError) {
                clearResult();
                connectionError = false;
            }
        }
        catch {
            setConnection(false, serviceName + "未连接");
            element("model-note").textContent = "请确认服务可用，再点“重新连接”。";
        }
        finally {
            clearTimeout(timeout);
            connecting = false;
            updateControls();
        }
    }
    element("choose").addEventListener("click", () => element("file").click());
    element("replace").addEventListener("click", () => element("file").click());
    element("clear").addEventListener("click", () => {
        setFile(null);
        element("choose").focus();
    });
    element("file").addEventListener("change", (event) => {
        const input = event.target;
        const selected = input.files[0];
        input.value = "";
        if (selected) {
            setFile(selected);
        }
    });
    for (const type of ["dragenter", "dragover"]) {
        element("dropzone").addEventListener(type, (event) => {
            event.preventDefault();
            element("dropzone").classList.add("is-dragging");
        });
    }
    element("dropzone").addEventListener("dragleave", (event) => {
        if (!element("dropzone").contains(event.relatedTarget)) {
            element("dropzone").classList.remove("is-dragging");
        }
    });
    element("dropzone").addEventListener("drop", (event) => {
        event.preventDefault();
        element("dropzone").classList.remove("is-dragging");
        if (event.dataTransfer.files.length !== 1) {
            selectionId += 1;
            reading = false;
            updateControls();
            showError("每次请只放入一张单人照片。");
            return;
        }
        setFile(event.dataTransfer.files[0]);
    });
    for (const type of ["dragover", "drop"]) {
        window.addEventListener(type, (event) => event.preventDefault());
    }
    element("model").addEventListener("change", () => {
        cancelRequest();
        connectionError = false;
        clearResult();
        updateModelNote();
        updateControls();
    });
    element("predict").addEventListener("click", predict);
    element("reconnect").addEventListener("click", connect);
    window.addEventListener("pagehide", () => {
        selectionId += 1;
        cancelRequest();
        if (previewURL) {
            URL.revokeObjectURL(previewURL);
        }
        if (resultURL) {
            URL.revokeObjectURL(resultURL);
        }
    });
    connect();
})();
