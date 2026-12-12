import datetime

import cv2
import mediapipe as mp
import numpy as np

BOARD_WIDTH = 960
BOARD_HEIGHT = 720
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
SIDEBAR_WIDTH = 320
WINDOW_WIDTH = BOARD_WIDTH + SIDEBAR_WIDTH

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)
mp_draw = mp.solutions.drawing_utils

colors = {
    "Red": (0, 0, 255),
    "Yellow": (0, 255, 255),
    "Green": (0, 180, 0),
    "Blue": (255, 0, 0),
    "Violet": (180, 60, 180),
    "Black": (20, 20, 20),
}
color_names = list(colors)

board = np.full((BOARD_HEIGHT, BOARD_WIDTH, 3), 255, dtype=np.uint8)
pages = [board.copy()]
page_index = 0
history = []
current_color = "Black"
brush_sizes = [6, 12, 24]
brush_index = 1
eraser = False
drawing = True
previous_point = None
pinch_was_active = False
toast = ""
toast_until = 0
recording = False
video_writer = None
show_grid = False
draw_mode = "PEN"
shape_start = None
text_mode = False
text_buffer = ""
mouse_drawing = False
mouse_previous = None
text_mode_point = (40, 40)
fps = 0
last_fps_time = cv2.getTickCount()


def push_history():
    if len(history) >= 20:
        history.pop(0)
    history.append(board.copy())


def set_toast(message):
    global toast, toast_until
    toast = message
    toast_until = cv2.getTickCount() + cv2.getTickFrequency() * 1.5


def clear_board():
    global board
    push_history()
    board[:] = 255
    pages[page_index] = board.copy()
    set_toast("Board cleared")


def undo():
    global board
    if history:
        board = history.pop()
        pages[page_index] = board.copy()
        set_toast("Last action undone")
    else:
        set_toast("Nothing to undo")


def save_board():
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"whiteboard_page_{page_index + 1}_{timestamp}.png"
    cv2.imwrite(filename, board)
    set_toast(f"Saved {filename}")


def new_page():
    global board, page_index
    pages[page_index] = board.copy()
    board = np.full((BOARD_HEIGHT, BOARD_WIDTH, 3), 255, dtype=np.uint8)
    pages.append(board.copy())
    page_index = len(pages) - 1
    history.clear()
    set_toast(f"Page {page_index + 1} created")


def change_page(direction):
    global board, page_index
    pages[page_index] = board.copy()
    page_index = max(0, min(len(pages) - 1, page_index + direction))
    board = pages[page_index].copy()
    history.clear()
    set_toast(f"Page {page_index + 1} of {len(pages)}")


def paint_shape(canvas, start, end, mode):
    paint_color = (255, 255, 255) if eraser else colors[current_color]
    thickness = max(2, brush_sizes[brush_index] // 2)
    if mode == "LINE":
        cv2.line(canvas, start, end, paint_color, thickness)
    elif mode in ("RECTANGLE", "RECT"):
        cv2.rectangle(canvas, start, end, paint_color, thickness)
    elif mode == "CIRCLE":
        radius = int(np.hypot(end[0] - start[0], end[1] - start[1]))
        cv2.circle(canvas, start, radius, paint_color, thickness)


def place_text(x, y):
    global text_mode, text_buffer, text_mode_point
    text_mode = True
    text_buffer = ""
    text_mode_point = (x, y)
    set_toast("Type notes, Enter to place")
    return text_mode_point


def draw_grid(frame):
    if not show_grid:
        return
    for x in range(0, BOARD_WIDTH, 40):
        cv2.line(frame, (x, 0), (x, BOARD_HEIGHT), (220, 220, 220), 1)
    for y in range(0, BOARD_HEIGHT, 40):
        cv2.line(frame, (0, y), (BOARD_WIDTH, y), (220, 220, 220), 1)


def toggle_recording(frame_size):
    global recording, video_writer
    if not recording:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        video_writer = cv2.VideoWriter(
            f"blackboard_{timestamp}.mp4", fourcc, 20.0, frame_size
        )
        if not video_writer.isOpened():
            set_toast("Recording could not start")
            video_writer.release()
            video_writer = None
            return
        recording = True
        set_toast("Recording started")
    else:
        recording = False
        video_writer.release()
        video_writer = None
        set_toast("Recording stopped")


def finger_is_up(landmarks, tip_id, pip_id):
    return landmarks.landmark[tip_id].y < landmarks.landmark[pip_id].y


def rounded_button(frame, rect, text, active=False, accent=None):
    x1, y1, x2, y2 = rect
    base = accent if active and accent is not None else (48, 48, 48)
    cv2.rectangle(frame, (x1, y1), (x2, y2), base, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (100, 100, 100), 1)
    cv2.putText(
        frame,
        text,
        (x1 + 12, y1 + 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def draw_sidebar(frame, camera_preview):
    sidebar = np.full((BOARD_HEIGHT, SIDEBAR_WIDTH, 3), (25, 25, 25), dtype=np.uint8)

    preview = cv2.resize(camera_preview, (SIDEBAR_WIDTH, 240))
    sidebar[0:240, 0:SIDEBAR_WIDTH] = preview

    cv2.putText(
        sidebar,
        "AIR WHITEBOARD",
        (18, 258),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(sidebar, "COLOR", (18, 305), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)
    color_rects = {}
    x = 18
    for name in color_names:
        rect = (x, 320, x + 42, 362)
        color_rects[name] = rect
        cv2.rectangle(sidebar, (rect[0], rect[1]), (rect[2], rect[3]), colors[name], -1)
        cv2.rectangle(sidebar, (rect[0], rect[1]), (rect[2], rect[3]), (255, 255, 255), 2 if name == current_color else 1)
        x += 48

    cv2.putText(sidebar, "BRUSH SIZE", (18, 398), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)
    size_rects = []
    for index, size in enumerate(brush_sizes):
        cx = 48 + index * 82
        rect = (cx - 28, 412, cx + 28, 468)
        size_rects.append(rect)
        cv2.circle(sidebar, (cx, 440), size // 2 + 4, (220, 220, 220), -1 if index == brush_index else 2)
        cv2.rectangle(sidebar, (rect[0], rect[1]), (rect[2], rect[3]), (255, 255, 255), 2 if index == brush_index else 1)

    rounded_button(sidebar, (18, 486, 146, 536), "ERASER", eraser, (175, 70, 70))
    rounded_button(sidebar, (156, 486, 302, 536), "CLEAR", False)
    rounded_button(sidebar, (18, 546, 146, 596), "UNDO", False)
    rounded_button(sidebar, (156, 546, 302, 596), "SAVE", False)

    rounded_button(sidebar, (18, 606, 302, 656), "STOP RECORDING" if recording else "START RECORDING", recording, (55, 110, 220))

    rounded_button(sidebar, (18, 270, 92, 300), "PREV", False)
    cv2.putText(sidebar, f"{page_index + 1}/{len(pages)}", (118, 291), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
    rounded_button(sidebar, (206, 270, 302, 300), "NEXT", False)

    cv2.putText(sidebar, "TOOLS", (18, 305 + 360), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)
    tool_y = 676
    tools = ["PEN", "LINE", "RECT", "CIRCLE", "TEXT", "GRID"]
    for index, tool in enumerate(tools):
        column = index % 3
        row = index // 3
        x1 = 18 + column * 98
        y1 = tool_y + row * 36
        active = (tool == draw_mode or tool == "GRID" and show_grid)
        cv2.rectangle(sidebar, (x1, y1), (x1 + 88, y1 + 30), (75, 75, 75) if active else (48, 48, 48), -1)
        cv2.putText(sidebar, tool, (x1 + 10, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

    cv2.putText(sidebar, "Draw: index finger", (18, 674), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)
    cv2.putText(sidebar, "Use pinch to select controls", (18, 706), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)

    frame[0:BOARD_HEIGHT, BOARD_WIDTH:WINDOW_WIDTH] = sidebar
    return color_rects, size_rects


def point_in_rect(point, rect):
    x, y = point
    return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]


def set_draw_mode(mode):
    global draw_mode, shape_start
    draw_mode = mode
    shape_start = None
    set_toast(f"{mode.title()} tool selected")


def activate_sidebar(point, color_rects, size_rects):
    global eraser, brush_index, current_color, show_grid

    if color_rects is None:
        color_rects = {}
        x = 18
        for name in color_names:
            color_rects[name] = (x, 320, x + 42, 362)
            x += 48

    if size_rects is None:
        size_rects = []
        for index in range(len(brush_sizes)):
            cx = 48 + index * 82
            size_rects.append((cx - 28, 412, cx + 28, 468))

    for name, rect in color_rects.items():
        if point_in_rect(point, rect):
            current_color = name
            eraser = False
            set_toast(f"{name} selected")
            return

    for index, rect in enumerate(size_rects):
        if point_in_rect(point, rect):
            brush_index = index
            set_toast(f"Brush size {brush_sizes[index]}")
            return

    if point_in_rect(point, (18, 270, 92, 300)):
        change_page(-1)
    elif point_in_rect(point, (206, 270, 302, 300)):
        change_page(1)
    elif point_in_rect(point, (18, 486, 146, 536)):
        eraser = not eraser
        set_toast("Eraser on" if eraser else "Eraser off")
    elif point_in_rect(point, (156, 486, 302, 536)):
        clear_board()
    elif point_in_rect(point, (18, 546, 146, 596)):
        undo()
    elif point_in_rect(point, (156, 546, 302, 596)):
        save_board()
    elif point_in_rect(point, (18, 606, 302, 656)):
        toggle_recording((WINDOW_WIDTH, BOARD_HEIGHT))

    tools = ["PEN", "LINE", "RECT", "CIRCLE", "TEXT", "GRID"]
    for index, tool in enumerate(tools):
        column = index % 3
        row = index // 3
        rect = (18 + column * 98, 676 + row * 36, 106 + column * 98, 706 + row * 36)
        if point_in_rect(point, rect):
            if tool == "GRID":
                show_grid = not show_grid
                set_toast("Grid on" if show_grid else "Grid off")
            else:
                set_draw_mode(tool)
            return


mouse_point = None


def mouse_callback(event, x, y, flags, param):
    global mouse_point, mouse_drawing, mouse_previous, shape_start

    mouse_point = (x, y)
    if x >= BOARD_WIDTH:
        if event == cv2.EVENT_LBUTTONDOWN:
            activate_sidebar((x - BOARD_WIDTH, y), None, None)
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        mouse_drawing = True
        mouse_previous = (x, y)
        if draw_mode in ("LINE", "RECT", "CIRCLE"):
            shape_start = (x, y)
        elif draw_mode == "TEXT":
            place_text(x, y)
    elif event == cv2.EVENT_LBUTTONUP:
        mouse_drawing = False
        if draw_mode in ("LINE", "RECT", "CIRCLE") and shape_start:
            push_history()
            paint_shape(board, shape_start, (x, y), draw_mode)
            shape_start = None
        mouse_previous = None
    elif event == cv2.EVENT_MOUSEMOVE and mouse_drawing:
        if draw_mode == "PEN":
            paint_color = (255, 255, 255) if eraser else colors[current_color]
            cv2.line(board, mouse_previous, (x, y), paint_color, brush_sizes[brush_index])
            mouse_previous = (x, y)


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Check camera permissions and close other apps using the camera.")

window_name = "Air Blackboard"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, WINDOW_WIDTH, BOARD_HEIGHT)
cv2.setMouseCallback(window_name, mouse_callback)

while True:
    success, camera_frame = cap.read()
    if not success:
        break

    camera_frame = cv2.flip(camera_frame, 1)
    camera_frame = cv2.resize(camera_frame, (CAMERA_WIDTH, CAMERA_HEIGHT))

    rgb = cv2.cvtColor(camera_frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    display = np.zeros((BOARD_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)
    display[0:BOARD_HEIGHT, 0:BOARD_WIDTH] = board
    draw_grid(display)

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(camera_frame, hand, mp_hands.HAND_CONNECTIONS)

        index_tip = hand.landmark[8]
        thumb_tip = hand.landmark[4]
        camera_point = (
            int(index_tip.x * CAMERA_WIDTH),
            int(index_tip.y * CAMERA_HEIGHT),
        )

        index_up = finger_is_up(hand, 8, 6)
        middle_up = finger_is_up(hand, 12, 10)

        pinch_distance = int(
            np.hypot(
                (thumb_tip.x - index_tip.x) * CAMERA_WIDTH,
                (thumb_tip.y - index_tip.y) * CAMERA_HEIGHT,
            )
        )
        pinch_active = pinch_distance < 38

        camera_x_ratio = camera_point[0] / CAMERA_WIDTH
        sidebar_x = max(0, min(SIDEBAR_WIDTH, int((camera_point[0] - 480) / 160 * SIDEBAR_WIDTH)))
        sidebar_point = (
            sidebar_x,
            int((camera_point[1] / CAMERA_HEIGHT) * BOARD_HEIGHT),
        )

        is_sidebar = camera_point[0] >= 480
        if is_sidebar:
            previous_point = None
            color_rects, size_rects = draw_sidebar(display, camera_frame)

            cv2.circle(display, (BOARD_WIDTH + sidebar_point[0], sidebar_point[1]), 10, (255, 255, 255), 2)

            if pinch_active and not pinch_was_active:
                activate_sidebar(sidebar_point, color_rects, size_rects)
        else:
            board_point = (
                int(index_tip.x * BOARD_WIDTH),
                int(index_tip.y * BOARD_HEIGHT),
            )

            if index_up and not middle_up and drawing:
                if draw_mode == "PEN":
                    radius = brush_sizes[brush_index]
                    paint_color = (255, 255, 255) if eraser else colors[current_color]

                    if previous_point is not None:
                        cv2.line(board, previous_point, board_point, paint_color, radius)
                    else:
                        cv2.circle(board, board_point, radius // 2, paint_color, -1)

                    cv2.circle(display, board_point, radius // 2 + 3, paint_color, 2)
                    previous_point = board_point
                elif draw_mode in ("LINE", "RECT", "CIRCLE"):
                    if shape_start is None:
                        shape_start = board_point
                    cv2.circle(display, board_point, 8, (255, 255, 255), 2)
                    paint_shape(display, shape_start, board_point, draw_mode)
                elif draw_mode == "TEXT" and pinch_active and not pinch_was_active:
                    place_text(board_point[0], board_point[1])
            elif shape_start is not None:
                push_history()
                paint_shape(board, shape_start, board_point, draw_mode)
                shape_start = None
                previous_point = None
            else:
                previous_point = None
                cv2.circle(display, board_point, 10, (255, 255, 255), 2)

        pinch_was_active = pinch_active
    else:
        previous_point = None
        pinch_was_active = False

    color_rects, size_rects = draw_sidebar(display, camera_frame)

    now = cv2.getTickCount()
    fps = 0.9 * fps + 0.1 * cv2.getTickFrequency() / max(1, now - last_fps_time)
    last_fps_time = now

    status = f"{draw_mode}  |  {'ERASER' if eraser else current_color.upper()}  |  Size: {brush_sizes[brush_index]}  |  {int(fps)} FPS"
    cv2.rectangle(display, (0, 0), (BOARD_WIDTH, 48), (245, 245, 245), -1)
    cv2.putText(display, status, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (30, 30, 30), 2)

    cv2.rectangle(display, (0, BOARD_HEIGHT - 34), (BOARD_WIDTH, BOARD_HEIGHT), (235, 235, 235), -1)
    cv2.putText(display, "Mouse: click controls | Hand: pinch controls | C clear | U undo | N new page", (18, BOARD_HEIGHT - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (50, 50, 50), 1)

    if recording:
        cv2.circle(display, (WINDOW_WIDTH - 35, 28), 10, (45, 45, 245), -1)

    if toast and cv2.getTickCount() < toast_until:
        cv2.rectangle(display, (280, 650), (680, 710), (35, 35, 35), -1)
        cv2.putText(display, toast, (300, 687), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)

    if recording:
        video_writer.write(display)

    cv2.imshow(window_name, display)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break
    if text_mode:
        if key == 13:
            push_history()
            paint_color = (255, 255, 255) if eraser else colors[current_color]
            cv2.putText(board, text_buffer, text_mode_point, cv2.FONT_HERSHEY_SIMPLEX, 0.8, paint_color, 2, cv2.LINE_AA)
            text_mode = False
            text_buffer = ""
            set_toast("Text added")
        elif key == 8:
            text_buffer = text_buffer[:-1]
        elif 32 <= key <= 126:
            text_buffer += chr(key)
        continue
    if key == ord("c"):
        clear_board()
    elif key == ord("u"):
        undo()
    elif key == ord("e"):
        eraser = not eraser
        set_toast("Eraser on" if eraser else "Eraser off")
    elif key == ord("s"):
        save_board()
    elif key == ord("v"):
        toggle_recording((WINDOW_WIDTH, BOARD_HEIGHT))
    elif key == ord("g"):
        show_grid = not show_grid
        set_toast("Grid on" if show_grid else "Grid off")
    elif key == ord("1"):
        set_draw_mode("PEN")
    elif key == ord("2"):
        set_draw_mode("LINE")
    elif key == ord("3"):
        set_draw_mode("RECT")
    elif key == ord("4"):
        set_draw_mode("CIRCLE")
    elif key == ord("5"):
        set_draw_mode("TEXT")
    elif key == ord("n"):
        new_page()
    elif key == 81:
        change_page(-1)
    elif key == 83:
        change_page(1)

cap.release()
if video_writer:
    video_writer.release()
hands.close()
cv2.destroyAllWindows()
