// Device selection is shared by the segmentation and energy forms.
function runtimePicker(selector, model, status) {
    const modes = {
        auto: ['自动 · 优先 GPU', 'auto', 'auto', 'fp32'],
        cuda: ['GPU · PyTorch FP32', 'torch', 'cuda', 'fp32'],
        fp16: ['GPU · PyTorch FP16', 'torch', 'cuda', 'fp16'],
        onnx: ['CPU · ONNX Runtime', 'onnx', 'cpu', 'fp32'],
        torch: ['CPU · PyTorch', 'torch', 'cpu', 'fp32']
    };
    for (const [id, [label]] of Object.entries(modes)) {
        selector.add(new Option(label, id));
    }
    let health = null;
    function refresh() {
        if (!health) return;
        const available = health.available[model.value] || [];
        for (const option of selector.options) {
            const [, backend, device] = modes[option.value];
            option.disabled = backend !== 'auto' &&
                (!available.includes(backend) || !health.backends.includes(backend) ||
                 (device === 'cuda' && !health.cuda));
        }
        if (selector.selectedOptions[0]?.disabled) selector.value = 'auto';
        const chosen = selector.value === 'auto' ? health.preferred[model.value] : null;
        const device = chosen?.device || modes[selector.value][2];
        status.textContent = device === 'cuda' ? 'GPU 可用' : device === 'cpu' ? 'CPU' : '缺少环境或权重';
        status.title = health.cuda || '未检测到可用的 CUDA 环境';
    }
    model.addEventListener('change', refresh);
    selector.addEventListener('change', refresh);
    fetch('/api/health').then(r => r.json()).then(data => {
        health = data;
        refresh();
    }).catch(() => { status.textContent = '离线'; });
    return {
        append(form) {
            const [, backend, device, precision] = modes[selector.value];
            form.append('backend', backend);
            form.append('device', device);
            form.append('precision', precision);
        },
        show(info) {
            const device = info.device === 'cuda' ? 'GPU' : 'CPU';
            status.textContent = device + ' · ' + info.precision.toUpperCase();
            status.title = info.fallback || (device === 'GPU' ? health?.cuda : 'CPU') || '';
            if (info.fallback) status.textContent += ' · 显存不足，已回退';
        }
    };
}
