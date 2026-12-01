"""Embedded cumulative spike plot for the fly-reflex demo."""


def draw_response(canvas, spike_times, elapsed_ms, threshold, window_ms):
    canvas.delete("all")
    left, top = 77, 14
    right, bottom = max(180, canvas.winfo_width() - 25), 139
    y_max = max(40, 10 * ((max(len(spike_times), threshold) + 9) // 10))
    elapsed = min(max(0, elapsed_ms), window_ms)

    def x(ms):
        return left + (right - left) * ms / window_ms

    def y(count):
        return bottom - (bottom - top) * count / y_max

    for index in range(5):
        count = y_max * index / 4
        ms = window_ms * index / 4
        canvas.create_line(left, y(count), right, y(count), fill="#2c4055")
        canvas.create_text(left - 10, y(count), text=f"{count:g}", anchor="e", fill="#c7d7e8")
        canvas.create_text(x(ms), bottom + 12, text=f"{ms:g}", fill="#c7d7e8")
    canvas.create_line(left, top, left, bottom, right, bottom, fill="#a7bad0")
    canvas.create_text(19, (top + bottom) / 2, text="aBN1 spikes (cumulative)", angle=90, fill="#edf3fa")
    canvas.create_text((left + right) / 2, bottom + 32, text="Time after tap (ms)", fill="#edf3fa")
    canvas.create_line(left, y(threshold), right, y(threshold), fill="#ffca75", dash=(4, 4))
    canvas.create_text(right - 5, y(threshold) - 9, text=f"Trigger: {threshold}", anchor="e", fill="#ffca75")
    points = [left, bottom]
    count = 0
    for ms in spike_times:
        if ms > elapsed:
            break
        points.extend((x(ms), y(count), x(ms), y(count + 1)))
        count += 1
    points.extend((x(elapsed), y(count)))
    canvas.create_line(*points, fill="#63e2cb", width=3)
