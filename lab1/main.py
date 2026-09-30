import cv2
import numpy as np
import math

from scipy.signal import find_peaks

IMAGE_PATH = "IMG_8317.jpeg"
PARALLEL_TOLERANCE = 3.0
DESKEW_THRESHOLD = 0.3


def order_points(points):
    points = np.asarray(points, dtype=np.float32)

    s = points.sum(axis=1)
    diff = points[:, 1] - points[:, 0]

    top_left = points[np.argmin(s)]
    top_right = points[np.argmin(diff)]
    bottom_right = points[np.argmax(s)]
    bottom_left = points[np.argmax(diff)]

    return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)


def find_document_corners(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    L, A, B = cv2.split(lab)

    smooth_L = cv2.GaussianBlur(L, (31, 31), 0)
    blurred = cv2.GaussianBlur(L, (5, 5), 0)

    laplacian = cv2.Laplacian(blurred, cv2.CV_32F)
    texture = np.abs(laplacian)

    mask = ((smooth_L > 175) & (texture < 4)).astype(np.uint8) * 255

    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        raise RuntimeError("Не удалось найти область документа")

    image_area = image.shape[0] * image.shape[1]

    candidates = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < 0.2 * image_area:
            continue

        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

        candidates.append((area, approx))

    if not candidates:
        raise RuntimeError("Не найден подходящий контур документа")

    candidates.sort(key=lambda x: x[0], reverse=True)

    area, approx = candidates[0]

    if len(approx) == 4:
        corners = approx.reshape(4, 2)
    else:
        contour = contours[np.argmax([cv2.contourArea(c) for c in contours])]
        rect = cv2.minAreaRect(contour)
        corners = cv2.boxPoints(rect)

    return order_points(corners)


def draw_corners(image, corners):
    result = image.copy()

    corners_int = corners.astype(np.int32)

    cv2.polylines(result, [corners_int], True, (0, 0, 255), 5)

    names = ["TL", "TR", "BR", "BL"]

    for point, name in zip(corners_int, names):
        x, y = point

        cv2.circle(result, (x, y), 10, (0, 255, 0), -1)
        cv2.putText(result, name, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    return result


def perspective_transform(image, corners):
    tl, tr, br, bl = corners

    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    width = int(max(width_top, width_bottom))

    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)
    height = int(max(height_left, height_right))

    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32
    )

    matrix = cv2.getPerspectiveTransform(corners, destination)
    warped = cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_CUBIC)

    return warped, matrix


def find_lines(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    edges = cv2.Canny(gray, 50, 150)

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 720,
        threshold=80,
        minLineLength=int(min(image.shape[:2]) * 0.25),
        maxLineGap=20
    )

    result = []

    if lines is None:
        return result

    lines = np.asarray(lines).reshape(-1, 4)

    for line in lines:
        x1, y1, x2, y2 = map(int, line)

        length = math.hypot(x2 - x1, y2 - y1)
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))

        if angle > 90:
            angle -= 180

        if angle < -90:
            angle += 180

        result.append({
            "points": (x1, y1, x2, y2),
            "length": length,
            "angle": angle
        })

    result.sort(key=lambda x: x["length"], reverse=True)

    return result


def angle_difference(a, b):
    diff = abs(a - b)

    if diff > 90:
        diff = 180 - diff

    return diff


def find_parallel_pairs(lines, tolerance=3):
    pairs = []

    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            a1 = lines[i]["angle"]
            a2 = lines[j]["angle"]

            difference = angle_difference(a1, a2)

            if difference <= tolerance:
                pairs.append({
                    "line1": lines[i],
                    "line2": lines[j],
                    "difference": difference
                })

    return pairs


def estimate_document_angle(lines):
    horizontal_angles = []

    for line in lines:
        angle = line["angle"]

        if abs(angle) < 15:
            horizontal_angles.append(angle)

    if len(horizontal_angles) < 3:
        return 0.0

    return float(np.median(horizontal_angles))


def rotate_image(image, angle):
    h, w = image.shape[:2]

    center = (w / 2, h / 2)

    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    result = cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )

    return result


def create_text_mask(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))

    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    _, binary = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    return binary


def remove_horizontal_rules(binary):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (100, 1))

    horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    result = cv2.subtract(binary, horizontal_lines)

    return result


def find_text_lines(binary):
    h, w = binary.shape

    x0 = int(0.08 * w)
    x1 = int(0.92 * w)

    y0 = int(0.05 * h)
    y1 = int(0.95 * h)

    roi = binary[y0:y1, x0:x1]
    roi = remove_horizontal_rules(roi)

    dilated = cv2.dilate(roi, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1)))

    projection = np.sum(dilated > 0, axis=1).astype(np.float32)

    projection_smooth = cv2.GaussianBlur(projection.reshape(-1, 1), (1, 5), 0).ravel()

    peaks, _ = find_peaks(projection_smooth, distance=10, prominence=15)

    lines = []

    for peak in peaks:
        peak_value = projection_smooth[peak]

        if peak_value <= 0:
            continue

        threshold = max(2, peak_value * 0.15)

        top = peak

        while top > 0:
            if projection_smooth[top] < threshold:
                break
            top -= 1

        bottom = peak

        while bottom < len(projection_smooth) - 1:
            if projection_smooth[bottom] < threshold:
                break
            bottom += 1

        top += y0
        bottom += y0

        if bottom - top < 3:
            continue

        lines.append((top, bottom))

    lines.sort(key=lambda x: x[0])

    corrected = []

    for line in lines:
        if not corrected:
            corrected.append(list(line))
            continue

        previous = corrected[-1]

        if line[0] <= previous[1]:
            middle = (previous[1] + line[0]) // 2

            previous[1] = middle
            line = [middle + 1, line[1]]

        if line[1] > line[0]:
            corrected.append(list(line))

    return corrected


def count_characters_in_line(binary, line):
    y1, y2 = line

    h, w = binary.shape

    y1 = max(0, y1 - 2)
    y2 = min(h, y2 + 2)

    roi = binary[y1:y2, :].copy()
    roi = remove_horizontal_rules(roi)

    text = (roi > 0).astype(np.uint8)

    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    text = cv2.morphologyEx(text, cv2.MORPH_CLOSE, vertical_kernel)

    projection = np.sum(text > 0, axis=0)

    intervals = []

    inside = False
    start = 0

    for x, value in enumerate(projection):
        occupied = value > 0

        if occupied and not inside:
            start = x
            inside = True

        elif not occupied and inside:
            end = x - 1

            if end >= start:
                intervals.append([start, end])

            inside = False

    if inside:
        intervals.append([start, len(projection) - 1])

    characters = []

    for x1, x2 in intervals:
        width = x2 - x1 + 1

        if width >= 2:
            characters.append((x1, x2))

    return characters


def count_text(binary):
    lines = find_text_lines(binary)

    all_characters = []

    for line in lines:
        chars = count_characters_in_line(binary, line)
        all_characters.append(chars)

    return lines, all_characters


def draw_text_results(image, lines, characters):
    result = image.copy()

    for i, line in enumerate(lines):
        y1, y2 = line

        cv2.rectangle(result, (0, y1), (result.shape[1] - 1, y2), (0, 0, 255), 1)
        cv2.putText(result, str(i + 1), (10, y1 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)

    for line, chars in zip(lines, characters):
        y1, y2 = line

        for x1, x2 in chars:
            cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 0), 1)

    return result


def main():
    image = cv2.imread(IMAGE_PATH)

    if image is None:
        raise FileNotFoundError(f"Не удалось открыть: {IMAGE_PATH}")

    print("Размер изображения:", image.shape)

    corners = find_document_corners(image)

    print("\n=== 1. УГЛЫ ДОКУМЕНТА ===")

    names = ["top-left", "top-right", "bottom-right", "bottom-left"]

    for name, point in zip(names, corners):
        print(f"{name}: ({point[0]:.1f}, {point[1]:.1f})")

    corners_image = draw_corners(image, corners)
    cv2.imwrite("output/01_corners.jpg", corners_image)

    warped, matrix = perspective_transform(image, corners)
    cv2.imwrite("output/02_warped.jpg", warped)

    print("\n=== 2. PERSPECTIVE TRANSFORM ===")
    print("Размер выровненного документа:", warped.shape)

    lines = find_lines(warped)

    print("\n=== 3. ПРЯМЫЕ ===")
    print("Всего найдено линий:", len(lines))

    for i, line in enumerate(lines[:10]):
        print(f"Линия {i + 1}: length={line['length']:.1f}, angle={line['angle']:.3f}°")

    parallel_pairs = find_parallel_pairs(lines, PARALLEL_TOLERANCE)

    print("Параллельных пар:", len(parallel_pairs))

    if parallel_pairs:
        max_difference = max(pair["difference"] for pair in parallel_pairs)
        print("Максимальная разница углов среди параллельных пар:", f"{max_difference:.3f}°")

    skew_angle = estimate_document_angle(lines)

    print("Оценка наклона:", f"{skew_angle:.3f}°")

    if abs(skew_angle) > DESKEW_THRESHOLD:
        aligned = rotate_image(warped, skew_angle)
        print("Выполнена дополнительная коррекция наклона.")
    else:
        aligned = warped.copy()
        print("Дополнительный поворот не требуется.")

    cv2.imwrite("output/03_aligned.jpg", aligned)

    text_mask = create_text_mask(aligned)
    cv2.imwrite("output/04_text_mask.jpg", text_mask)

    lines_text, characters = count_text(text_mask)

    real_lines = []
    real_characters = []

    for line, chars in zip(lines_text, characters):
        char_count = len(chars)

        if char_count < 100:
            real_lines.append(line)
            real_characters.append(chars)

    total_characters = sum(len(chars) for chars in real_characters)

    print("\n==============================")
    print("РЕЗУЛЬТАТ")
    print("==============================")

    print("Количество строк:", len(real_lines))
    print("Количество найденных символов:", total_characters)

    print("\nСимволов по строкам:")

    for i, chars in enumerate(real_characters):
        print(f"Строка {i + 1}: {len(chars)}")

    result = draw_text_results(aligned, real_lines, real_characters)
    cv2.imwrite("output/05_result.jpg", result)


if __name__ == "__main__":
    main()