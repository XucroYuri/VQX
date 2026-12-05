import unittest
from hashlib import shake_256
from importlib.util import find_spec
from io import BytesIO
from itertools import product
from unittest.mock import patch
from weakref import ref

from PIL import Image, ImageColor, ImageFile, features

from vqx import wd


def _generated_rgb(shape: tuple[int, int]) -> Image.Image:
    width, height = shape
    seed = f"{width}x{height}".encode("ascii")
    return Image.frombytes("RGB", shape, shake_256(seed).digest(3 * width * height))


def _full_square_resize(image: Image.Image, size: int) -> Image.Image:
    width, height = image.size
    side = max(width, height)
    if width != height:
        square = Image.new("RGB", (side, side), "white")
        square.paste(image, ((side - width) // 2, (side - height) // 2))
        image = square
    return image.resize((size, size), Image.Resampling.BICUBIC)


class WDResizeTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("numpy"), "NumPy is part of the optional WD runtime")
    def test_all_uint8_values_pack_into_contiguous_float32_bgr(self):
        import numpy as np

        pixels = np.arange(256, dtype=np.uint8)
        rgb = np.stack((pixels, np.roll(pixels, 17), 255 - pixels), axis=1)
        for shape in ((1, 256), (16, 16), (256, 1)):
            with self.subTest(shape=shape), Image.frombytes("RGB", shape, rgb.tobytes()) as image:
                expected = np.ascontiguousarray(np.asarray(image, dtype=np.float32)[None, :, :, ::-1])
                packed = wd._bgr_tensor(image, np)
                self.assertEqual(packed.shape, expected.shape)
                self.assertEqual(packed.dtype, np.float32)
                self.assertTrue(packed.flags.c_contiguous)
                self.assertEqual(packed.tobytes(), expected.tobytes())

    @unittest.skipUnless(find_spec("numpy"), "NumPy is part of the optional WD runtime")
    def test_inference_casts_an_independent_tensor_after_releasing_the_resized_image(self):
        import gc
        import sys
        from types import SimpleNamespace

        import numpy as np

        resize = wd._resize_wd
        packed_image = None
        casts = []

        def track_resize(image, size):
            nonlocal packed_image
            result = resize(image, size)
            packed_image = ref(result)
            return result

        def trace(frame, event, call):
            if (event == "c_call" and frame.f_code is wd._bgr_tensor.__code__
                    and getattr(call, "__name__", None) == "astype"):
                casts.append(packed_image() is None)

        def infer(names, feed):
            gc.collect()
            self.assertIsNone(packed_image())
            self.assertIsNone(names)
            self.assertEqual(feed["input"].tobytes(), expected)
            return (np.array([[0.125, 0.5, 0.75]], dtype=np.float32),)

        tagger = object.__new__(wd.WDTagger)
        tagger._np, tagger._session = np, SimpleNamespace(run=infer)
        tagger._size, tagger._input_name = 17, "input"
        tagger._signal_indices = {name: index for index, name in enumerate(wd.SIGNALS)}
        tagger._tag_count = len(wd.SIGNALS)
        for shape in ((17, 17), (17, 10), (11, 23), (640, 360)):
            with self.subTest(shape=shape), _generated_rgb(shape) as image, BytesIO() as serialized:
                image.save(serialized, "PNG")
                with _full_square_resize(image, tagger._size) as square:
                    expected = np.ascontiguousarray(np.asarray(square, dtype=np.float32)[None, :, :, ::-1]).tobytes()
                profile = sys.getprofile()
                with patch.object(wd, "_resize_wd", track_resize):
                    sys.setprofile(trace)
                    try:
                        scores = tagger.observe(serialized.getvalue())
                    finally:
                        sys.setprofile(profile)
                self.assertEqual(tuple(scores.values()), (0.125, 0.5, 0.75))
        self.assertEqual(casts, [True] * 4)

    @unittest.skipUnless(find_spec("numpy"), "NumPy is part of the optional WD runtime")
    def test_borrowed_tensor_keeps_dimensions_observed_after_cast(self):
        from types import SimpleNamespace

        import numpy as np

        with _generated_rgb((9, 1)) as image:
            original = image.size
            expected = wd._bgr_tensor(image, np).tobytes()

            def frombuffer(data, *, dtype):
                values = np.frombuffer(data, dtype=dtype)

                def cast(dtype):
                    image._size = (1, 9)
                    return values.astype(dtype)

                return SimpleNamespace(astype=cast)

            numpy = SimpleNamespace(frombuffer=frombuffer, uint8=np.uint8, float32=np.float32)
            try:
                for owned in (False, True):
                    with self.subTest(owned=owned):
                        image._size = original
                        packed = wd._bgr_tensor(image, numpy, owned=owned)
                        self.assertEqual(packed.shape, (1, 9, 1, 3))
                        self.assertEqual(packed.tobytes(), expected)
            finally:
                image._size = original
            image.load()

    def assert_resize_matches(self, image: Image.Image, size: int):
        with _full_square_resize(image, size) as expected, wd._resize_wd(image, size) as actual:
            self.assertEqual(actual.mode, "RGB")
            self.assertEqual(actual.size, (size, size))
            self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_generated_pixels_match_full_square_resize(self):
        shapes = list(product(range(1, 12), repeat=2))
        shapes.extend(((1, 17), (17, 1), (2, 127), (127, 2), (97, 101), (101, 97), (29, 29)))
        for shape in shapes:
            side = max(shape)
            sizes = sorted({1, 2, 3, max(1, side - 1), side, side + 1, 2 * side + 1})
            images = (
                ("varied", _generated_rgb(shape)),
                ("white", Image.new("RGB", shape, "white")),
                ("black", Image.new("RGB", shape, "black")),
                ("solid color", Image.new("RGB", shape, (1, 127, 254))),
            )
            for pattern, image in images:
                for size in sizes:
                    with self.subTest(source=shape, size=size, pattern=pattern):
                        self.assert_resize_matches(image, size)

    def test_padding_band_boundaries_match_full_square_resize(self):
        # Lengths 403 and 405 bracket the integral 4:1 resize at 404.
        for side, size in ((20, 10), (202, 101), (303, 101), (403, 101), (404, 101), (405, 101),
                           (700, 100), (1008, 16), (1024, 16), (1040, 16),
                           (129, 64), (130, 64), (132, 64), (136, 64), (144, 64), (160, 64), (575, 256)):
            step = side // size
            lengths = {1, step - 1, step, step + 1, size - 1, size, size + 1,
                       side // 2 - 1, side // 2, side // 2 + 1}
            for length in sorted(lengths):
                for shape in {(side, length), (length, side)}:
                    with self.subTest(source=shape, size=size), _generated_rgb(shape) as image:
                        self.assert_resize_matches(image, size)

    def test_cropping_away_bicubic_overlap_changes_an_edge_pixel(self):
        with Image.new("RGB", (404, 3), "black") as image, _full_square_resize(image, 101) as expected:
            with wd._resize_wd(image, 101) as actual:
                self.assertEqual(actual.tobytes(), expected.tobytes())
            # Output rows [48, 53) map to source rows [192, 212). Cropping there clips the kernel.
            with Image.new("RGB", (404, 20), "white") as tight_strip:
                tight_strip.paste(image, (0, 200 - 192))
                with tight_strip.resize((101, 5), Image.Resampling.BICUBIC) as tight_band:
                    self.assertNotEqual(tight_band.getpixel((0, 49 - 48)), expected.getpixel((0, 49)))

    def test_negative_lobes_leave_white_padding_saturated(self):
        resize = Image.Image.resize
        for side, strip, low, high in ((96, 10, 3, 7), (132, 14, 4.25, 9.75)):
            for shape in ((1, side), (side, 1)):
                with self.subTest(source=shape), Image.new("RGB", shape, "black") as image:
                    with _full_square_resize(image, 48) as expected:
                        boxes = []

                        def track(source, *args, **kwargs):
                            if kwargs.get("box") is not None:
                                boxes.append((source.size, args[0], kwargs["box"]))
                            return resize(source, *args, **kwargs)

                        with patch.object(Image.Image, "resize", track), wd._resize_wd(image, 48) as actual:
                            self.assertEqual(actual.tobytes(), expected.tobytes())
                        # Two active outputs retain their complete filter support.
                        if image.width == 1:
                            self.assertEqual(boxes, [((strip, side), (2, side), (low, 0, high, side))])
                        else:
                            self.assertEqual(boxes, [((48, strip), (48, 2), (0, low, 48, high))])

    def test_gray_padding_can_brighten_outside_the_positive_lobe(self):
        new_image = Image.new
        gray = (128, 128, 128)

        def gray_padding(mode, shape, color=0):
            return new_image(mode, shape, gray if color == "white" else color)

        with patch.object(Image, "new", gray_padding):
            for shape, pixel in (((1, 96), (22, 0)), ((96, 1), (0, 22))):
                with self.subTest(source=shape), new_image("RGB", shape, "black") as image:
                    with _full_square_resize(image, 48) as expected, wd._resize_wd(image, 48) as actual:
                        self.assertEqual(expected.getpixel(pixel), (133, 133, 133))
                        self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_repeated_geometry_observes_a_changed_pillow_white_color(self):
        for shape in ((1, 96), (96, 1), (672, 896), (1024, 1000)):
            size = 48 if max(shape) == 96 else 448
            with self.subTest(source=shape), Image.new("RGB", shape, "black") as image:
                with wd._resize_wd(image, size) as initial:
                    self.assertEqual(initial.getpixel((0, 0)), (255, 255, 255))
                try:
                    with patch.dict(ImageColor.colormap, white=(128, 128, 128)):
                        ImageColor.getrgb.cache_clear()
                        ImageColor.getcolor.cache_clear()
                        with _full_square_resize(image, size) as expected, wd._resize_wd(image, size) as actual:
                            self.assertEqual(expected.getpixel((0, 0)), (128, 128, 128))
                            self.assertEqual(actual.tobytes(), expected.tobytes())
                finally:
                    ImageColor.getrgb.cache_clear()
                    ImageColor.getcolor.cache_clear()

    def test_nonuniform_padding_fallback_reuses_the_first_measured_row(self):
        side, size = 404, 101
        allocate = Image.new
        calls = []

        def alternate_half(mode, extent, color=0):
            canvas = allocate(mode, extent, color)
            if color == "white" and extent in ((side, 1), (side, side)):
                if extent[1] == 1:
                    calls.append(extent)
                start = side // 2 if len(calls) > 1 else 0
                canvas.paste("black", (start, 0, start + side // 2, extent[1]))
            return canvas

        with _generated_rgb((side, 3)) as image, patch.object(Image, "new", alternate_half):
            with _full_square_resize(image, size) as expected, wd._resize_wd(image, size) as actual:
                self.assertEqual(actual.getpixel((0, 0)), (0, 0, 0))
                self.assertEqual(actual.tobytes(), expected.tobytes())
        self.assertEqual(calls, [(side, 1)])

    def test_mixed_weights_can_hide_a_sparse_pixel_in_a_solid_stripe(self):
        for shape, probe in (((9, 404), (48, 0)), ((404, 9), (0, 48))):
            with self.subTest(source=shape), Image.new("RGB", shape, "white") as sparse, Image.new("RGB", shape) as solid:
                if shape[0] == 9:
                    sparse.paste("black", (0, 0, 1, sparse.height))
                else:
                    sparse.paste("black", (0, 0, sparse.width, 1))
                for image, level in ((solid, 255), (sparse, 249)):
                    with _full_square_resize(image, 101) as expected, wd._resize_wd(image, 101) as actual:
                        self.assertEqual(expected.getpixel(probe), (level,) * 3)
                        self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_positive_lobe_crop_still_needs_the_full_bicubic_halo(self):
        with Image.new("RGB", (1, 96), "black") as image, Image.new("RGB", (8, 96), "white") as short:
            short.paste(image, (3, 0))  # Source columns [44, 52); full support needs [43, 53).
            with short.resize((2, 96), Image.Resampling.BICUBIC, box=(2, 0, 6, 96)) as band:
                self.assertEqual(band.getpixel((0, 0)), (146, 146, 146))
            with wd._resize_wd(image, 48) as actual:
                self.assertEqual(actual.getpixel((23, 0)), (144, 144, 144))
                self.assert_resize_matches(image, 48)

    def test_fractional_portrait_box_changes_rounding(self):
        shape, size = (53, 181), 36
        data = shake_256(b"53,181,1").digest(3 * shape[0] * shape[1])
        with Image.frombytes("RGB", shape, data) as image, Image.new("RGB", (101, 181), "white") as strip:
            strip.paste(image, (24, 0))
            box = (10 * 181 / size - 40, 0, 26 * 181 / size - 40, 181)
            with strip.resize((16, 181), Image.Resampling.BICUBIC, box=box) as band:
                with band.resize((16, size), Image.Resampling.BICUBIC) as fractional:
                    self.assertEqual(fractional.getpixel((4, 26)), (118, 136, 128))
            with wd._resize_wd(image, size) as actual:
                self.assertEqual(actual.getpixel((14, 26)), (118, 137, 128))
                self.assert_resize_matches(image, size)

    def test_close_nondyadic_scale_changes_a_channel(self):
        from math import isclose
        import struct

        side, size = 954, 381
        high = 319.496062992126
        rounded_high, = struct.unpack("f", struct.pack("f", high))
        self.assertTrue(isclose((rounded_high - 4) / 126, side / size))
        data = shake_256(b"954,381,305,isclose").digest(305 * 56 * 3)[-305 * 3:]
        with Image.frombytes("RGB", (305, 1), data) as pattern, Image.new("RGB", (side, 1), "white") as row:
            row.paste(pattern, (324, 0))
            with row.resize((size, 1), Image.Resampling.BICUBIC) as full, row.crop((314, 0, 638, 1)) as strip:
                with strip.resize((126, 1), Image.Resampling.BICUBIC, box=(4, 0, high, 1)) as wrong:
                    self.assertEqual(full.getpixel((143, 0)), (108, 124, 77))
                    self.assertEqual(wrong.getpixel((143 - 127, 0)), (108, 124, 78))
            with pattern.resize((305, side), Image.Resampling.NEAREST) as portrait:
                self.assert_resize_matches(portrait, size)

    def test_rounded_fractional_box_must_take_the_fallback_path(self):
        side, size = 181, 36
        data = shake_256(b"round26-181:7:46").digest(21)
        with Image.frombytes("RGB", (1, 7), data) as content, Image.new("RGB", (1, side), "white") as column:
            column.paste(content, (0, 87))
            with column.resize((1, size), Image.Resampling.BICUBIC) as full, column.crop((0, 67, 1, 114)) as strip:
                box = (0, 101 / 12, 1, 463 / 12)
                with strip.resize((1, 6), Image.Resampling.BICUBIC, box=box) as wrong:
                    self.assertEqual(full.getpixel((0, 18))[1], 158)
                    self.assertEqual(wrong.getpixel((0, 3))[1], 159)
            with content.resize((side, 7), Image.Resampling.NEAREST) as panorama:
                resize = Image.Image.resize

                def reject_fractional_boxes(image, *args, **kwargs):
                    if image.mode == "RGB":
                        self.assertNotIn("box", kwargs)
                    return resize(image, *args, **kwargs)

                with patch.object(Image.Image, "resize", reject_fractional_boxes), wd._resize_wd(panorama, size) as actual:
                    self.assertEqual(actual.getpixel((0, 18))[1], 158)

    def test_exact_box_endpoints_can_still_give_a_rounded_float32_width(self):
        import struct

        def binary32(value):
            return struct.unpack("f", struct.pack("f", value))[0]

        side, size = 12289, 4096
        low, high = 5.332763671875, 4112.6669921875
        self.assertEqual((binary32(low), binary32(high)), (low, high))
        self.assertNotEqual(binary32(high - low), high - low)
        with Image.new("RGB", (side, 1), "white") as row:
            data = shake_256(b"round26-dyadic").digest(3 * size)
            with Image.frombytes("RGB", (size, 1), data) as content:
                row.paste(content, (4096, 0))
            with row.resize((size, 1), Image.Resampling.BICUBIC) as full, row.crop((4084, 0, 8202, 1)) as strip:
                with strip.resize((1369, 1), Image.Resampling.BICUBIC, box=(low, 0, high, 1)) as wrong:
                    self.assertEqual(full.getpixel((1612, 0))[0], 152)
                    self.assertEqual(wrong.getpixel((1612 - 1363, 0))[0], 153)

    def test_dyadic_at_float32_magnitude_limit_reverts_to_full_canvas(self):
        side, size = 8193, 4096
        # Check the guard before allocating the roughly 268 MiB square.
        new_image = Image.new
        with Image.new("RGB", (1, side), "black") as image:
            class SquarePath(Exception):
                pass

            def watch(mode, dimensions, color=0):
                if dimensions == (side, side):
                    raise SquarePath
                return new_image(mode, dimensions, color)

            with patch.object(Image, "new", watch), self.assertRaises(SquarePath):
                wd._resize_wd(image, size)

    def test_nonuniform_padding_row_matches_full_square_resize(self):
        side, size = 404, 101
        new_image = Image.new

        def striped_padding(mode, size, color=0):
            canvas = new_image(mode, size, color)
            # Give the full-square reference and the single-row resize the same two-color padding.
            if canvas.size in ((side, side), (side, 1)):
                canvas.paste("black", (0, 0, side // 2, canvas.height))
            return canvas

        with patch.object(Image, "new", striped_padding):
            for shape in ((side, 3), (3, side)):
                with self.subTest(source=shape), _generated_rgb(shape) as image:
                    self.assert_resize_matches(image, size)

    def test_reordering_bicubic_passes_changes_integer_rounding(self):
        with Image.frombytes("RGB", (2, 1), bytes((0, 0, 0, 2, 3, 255))) as image:
            with Image.new("RGB", (2, 2), "white") as square:
                square.paste(image, (0, 0))
                vertical = square.resize((2, 1), Image.Resampling.BICUBIC)
                vertical_first = vertical.resize((1, 1), Image.Resampling.BICUBIC)
                self.assertEqual(vertical_first.getpixel((0, 0)), (129, 129, 192))
            self.assertEqual(wd._resize_wd(image, 1).getpixel((0, 0)), (128, 129, 192))

    def test_portrait_band_uses_horizontal_rounding_first(self):
        size = 48
        bicubic = Image.Resampling.BICUBIC
        with Image.new("RGB", (1, 96), "white") as image, Image.new("RGB", (96, 96), "white") as square:
            image.putpixel((0, 0), (0, 0, 0))
            square.paste(image, (47, 0))
            with square.resize((96, size), bicubic) as vertical, vertical.resize((size, size), bicubic) as reversed_passes:
                self.assertEqual(reversed_passes.getpixel((23, 0)), (204, 204, 204))
            with wd._resize_wd(image, size) as actual:
                self.assertEqual(actual.getpixel((23, 0)), (203, 203, 203))
                self.assert_resize_matches(image, size)

    def test_padded_portrait_must_filter_source_and_white_edge_together(self):
        with Image.new("RGB", (40, 64), "black") as image:
            with _full_square_resize(image, 16) as full, Image.new("RGB", (16, 16), "white") as unpadded:
                unpadded.paste(image.resize((10, 16), Image.Resampling.BICUBIC), (3, 0))
                self.assertEqual([full.getpixel((x, 8))[0] for x in (2, 3)], [235, 20])
                self.assertEqual([unpadded.getpixel((x, 8))[0] for x in (2, 3)], [255, 0])
            self.assert_resize_matches(image, 16)

    def test_common_portrait_and_near_square_landscape_avoid_a_full_canvas(self):
        allocate = Image.new
        size = 448
        cases = ((540, 1024), (672, 896), (1080, 1920), (3024, 4032), (1024, 1000), (1280, 1000))
        for width, height in cases:
            side = max(width, height)
            for pattern in ("rgb", "edges"):
                with self.subTest(width=width, height=height, pattern=pattern), (
                    _generated_rgb((width, height)) if pattern == "rgb" else allocate("RGB", (width, height), "white")
                ) as image:
                    if pattern == "edges":
                        image.paste("black", (0, 0, 3, height))
                        image.paste((254, 2, 127), (width - 3, 0, width, height))

                    def clipped_new(mode, extent, color=0):
                        self.assertNotEqual(extent, (side, side), "allocated full padded canvas")
                        return allocate(mode, extent, color)

                    with _full_square_resize(image, size) as expected:
                        with patch.object(Image, "new", clipped_new), wd._resize_wd(image, size) as actual:
                            self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_portrait_releases_padded_source_before_the_vertical_resize(self):
        side, size, width = 3584, 448, 65
        _, count, start, stop, _, _ = wd._padded_box(side, size, width, True)
        allocate, resize = Image.new, Image.Image.resize
        padded = []
        vertical = []

        def track(mode, extent, color=0):
            image = allocate(mode, extent, color)
            if mode == "RGB" and extent == (stop - start, side):
                padded.append(ref(image))
            return image

        def inspect_vertical(image, dimensions, *args, **kwargs):
            if image.mode == "RGB" and image.size == (count, side) and dimensions == (count, size):
                self.assertEqual(len(padded), 1)
                vertical.append(padded[0]() is None)
            return resize(image, dimensions, *args, **kwargs)

        with _generated_rgb((width, side)) as image, _full_square_resize(image, size) as expected:
            with (patch.object(Image, "new", track), patch.object(Image.Image, "resize", inspect_vertical),
                  wd._resize_wd(image, size) as actual):
                self.assertEqual(actual.tobytes(), expected.tobytes())
        self.assertEqual(vertical, [True])

    def test_resampling_releases_owned_strip_before_destination_allocation(self):
        allocate, resize = Image.new, Image.Image.resize
        for width, height, size in ((65, 3584, 448), (3584, 65, 448)):
            side = max(width, height)
            with self.subTest(width=width, height=height), _generated_rgb((width, height)) as image:
                original = ref(image)
                with _full_square_resize(image, size) as expected:
                    strip = []
                    checked = []

                    def track(mode, extent, color=0):
                        if mode == "RGB" and extent == (size, size):
                            self.assertTrue(strip)
                            checked.append(strip[-1]() is None)
                            self.assertIs(original(), image)
                        result = allocate(mode, extent, color)
                        if mode == "RGB" and extent != (size, size):
                            strip.append(ref(result))
                        return result

                    def track_horizontal(source, extent, *args, **kwargs):
                        result = resize(source, extent, *args, **kwargs)
                        if source.mode == "RGB" and extent[1] == side and kwargs.get("box") is not None:
                            strip.append(ref(result))
                        return result

                    with (patch.object(Image, "new", track), patch.object(Image.Image, "resize", track_horizontal),
                          wd._resize_wd(image, size) as actual):
                        self.assertEqual(actual.tobytes(), expected.tobytes())
                    self.assertEqual(checked, [True])
                    self.assertEqual(image.size, (width, height))
                    image.load()

    def test_landscape_prefilter_expires_before_vertical_filtering(self):
        size = 64
        resize = Image.Image.resize
        for width, height in ((256, 242), (512, 32)):
            with self.subTest(width=width, height=height), _generated_rgb((width, height)) as image:
                prefiltered = []
                vertical = []

                def track(source, extent, *args, **kwargs):
                    if prefiltered and source.width == extent[0] == size and source.height != extent[1]:
                        vertical.append(prefiltered[0]() is None)
                    result = resize(source, extent, *args, **kwargs)
                    if source is image and extent == (size, height):
                        prefiltered.append(ref(result))
                    return result

                with _full_square_resize(image, size) as expected:
                    with patch.object(Image.Image, "resize", track), wd._resize_wd(image, size) as actual:
                        self.assertEqual(actual.tobytes(), expected.tobytes())
                self.assertEqual(vertical, [True])
                image.load()

    def test_landscape_vertical_none_keeps_the_full_canvas_fallback(self):
        resize = Image.Image.resize
        size = 64
        with _generated_rgb((256, 242)) as image, _full_square_resize(image, size) as expected:
            def omit_vertical(source, extent, *args, **kwargs):
                if source.size == (size, 256) and extent == (size, size):
                    return None
                return resize(source, extent, *args, **kwargs)

            with patch.object(Image.Image, "resize", omit_vertical), wd._resize_wd(image, size) as actual:
                self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_owned_portrait_expires_before_full_canvas_fallback_resize(self):
        side, size, width = 768, 128, 512
        resize = Image.Image.resize
        decoded = []
        fallback = []

        def source():
            image = _generated_rgb((width, side))
            decoded.append(ref(image))
            return image

        def track(image, extent, *args, **kwargs):
            if image.size == (side, side) and extent == (size, size):
                fallback.append(decoded[0]() is None)
            return resize(image, extent, *args, **kwargs)

        with _generated_rgb((width, side)) as image, _full_square_resize(image, size) as expected:
            with (patch.object(wd, "_padded_box", return_value=None), patch.object(Image.Image, "resize", track),
                  wd._resize_wd(source(), size) as actual):
                self.assertEqual(actual.tobytes(), expected.tobytes())
        self.assertEqual(fallback, [True])

    def test_new_portrait_band_falls_back_when_native_certificate_fails(self):
        size = 448
        with _generated_rgb((1080, 1920)) as image, _full_square_resize(image, size) as expected:
            with patch.object(wd, "_padded_box", return_value=None) as find_box, wd._resize_wd(image, size) as actual:
                find_box.assert_called_once_with(1920, size, 1080, True)
                self.assertEqual(actual.tobytes(), expected.tobytes())
            with (patch.object(Image, "MAX_IMAGE_PIXELS", (1920**2 - 1) // 2),
                  patch.object(wd, "_padded_box", side_effect=AssertionError("budget checked after crop")),
                  self.assertRaisesRegex(ValueError, "WD square canvas limit")):
                wd._resize_wd(image, size)

    def test_model_input_size_matches_full_square_resize(self):
        for shape in ((257, 127), (641, 358), (997, 17), (358, 641), (448, 448)):
            with self.subTest(source=shape), _generated_rgb(shape) as image:
                self.assert_resize_matches(image, 448)

    def test_landscape_passes_preserve_pixels_without_a_source_square(self):
        new_image = Image.new
        for width, height, size in ((256, 192, 101), (256, 191, 448), (257, 127, 448), (479, 359, 448),
                                    (512, 384, 256), (640, 360, 448), (768, 512, 448), (1001, 487, 448)):
            with (self.subTest(width=width, height=height, size=size), _generated_rgb((width, height)) as image,
                  _full_square_resize(image, size) as expected):
                def guarded_new(mode, dimensions, color=0):
                    self.assertNotEqual(dimensions, (width, width), "allocated a padded source square")
                    return new_image(mode, dimensions, color)

                with patch.object(Image, "new", guarded_new), wd._resize_wd(image, size) as actual:
                    self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_target_sized_canvas_is_returned_without_a_duplicate(self):
        for size, thin in ((17, 3), (256, 157), (448, 256), (449, 448)):
            for shape in ((size, thin), (thin, size)):
                with (self.subTest(shape=shape), _generated_rgb(shape) as image,
                      _full_square_resize(image, size) as expected):
                    with patch.object(Image.Image, "resize", side_effect=AssertionError("copied the canvas")):
                        with wd._resize_wd(image, size) as actual:
                            self.assertEqual(actual.tobytes(), expected.tobytes())
        with _generated_rgb((17, 17)) as square, wd._resize_wd(square, 17) as actual:
            self.assertIsNot(square, actual)
            before = square.getpixel((0, 0))
            actual.putpixel((0, 0), tuple(255 - value for value in before))
            self.assertEqual(square.getpixel((0, 0)), before)

    def test_measured_white_padding_matches_vertical_reference(self):
        bicubic = Image.Resampling.BICUBIC
        for side, size in ((96, 48), (133, 36), (2350, 448), (12003, 448), (12544, 448), (65537, 96)):
            with (self.subTest(side=side, size=size), Image.new("RGB", (side, 1), "white") as row,
                  Image.new("RGB", (1, side), "white") as column):
                with row.resize((size, 1), bicubic) as horizontal, column.resize((1, size), bicubic) as vertical:
                    self.assertEqual(horizontal.tobytes(), vertical.tobytes())
                    self.assertEqual(horizontal.getcolors(1), [(size, (255, 255, 255))])

    def test_model_size_panorama_uses_a_short_vertical_strip(self):
        size = 448
        resize = Image.Image.resize

        def check_strip_height(source, *args, **kwargs):
            if source.width > 1:
                self.assertLess(source.height, width, "vertical resize uses the full padded height")
            return resize(source, *args, **kwargs)

        for width in (3584, 3577):  # Integer scale 8 and dyadic scale 511/64.
            with self.subTest(width=width), _generated_rgb((width, 65)) as image, _full_square_resize(image, size) as expected:
                with patch.object(Image.Image, "resize", check_strip_height), wd._resize_wd(image, size) as actual:
                    self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_matching_scale_and_nearly_equal_center_can_change_a_pixel(self):
        side, size = 2040, 858
        row = Image.new("RGB", (side, 1), "white")
        self.addCleanup(row.close)
        row.paste((128, 128, 128), (850, 0, 1190, 1))
        row.putpixel((1104, 0), (83, 83, 83))
        row.putpixel((1106, 0), (103, 103, 103))
        full_scale = side / size
        cropped_scale = (684 - 4) / (572 - 286)
        self.assertEqual(full_scale, cropped_scale)
        with row.resize((size, 1), Image.Resampling.BICUBIC) as full, row.crop((676, 0, 1364, 1)) as strip:
            with strip.resize((286, 1), Image.Resampling.BICUBIC, box=(4, 0, 684, 1)) as wrong:
                self.assertEqual(full.getpixel((466, 0)), (128,) * 3)
                self.assertEqual(wrong.getpixel((180, 0)), (129,) * 3)
        self.assertFalse(wd._matching_bicubic_box(side, size, 286, 572, 676, 1364, 4, 684))

    def test_packed_certificates_match_individual_source_impulses(self):
        from fractions import Fraction
        from math import ceil, floor

        bicubic = Image.Resampling.BICUBIC
        outcomes = set()
        for side, size in ((181, 36), (151, 48), (293, 91), (517, 201), (954, 381)):
            step = Fraction(side, size)
            for first, last in ((0, 4), (size // 4, size // 4 + 3), (size // 2 - 2, size // 2 + 3),
                                (size - 4, size), (1, size - 1)):
                start = max(0, floor((first - Fraction(3, 2)) * step))
                stop = min(side, ceil((last + Fraction(3, 2)) * step))
                low, high = float(first * step - start), float(last * step - start)
                with self.subTest(side=side, first=first, last=last), Image.new("I", (side, 1)) as impulse:
                    identical = True
                    for index in range(start, stop):
                        impulse.putpixel((index, 0), 1 << 22)
                        full = impulse.resize((size, 1), bicubic).crop((first, 0, last, 1))
                        local = impulse.crop((start, 0, stop, 1)).resize(
                            (last - first, 1), bicubic, box=(low, 0, high, 1),
                        )
                        if local.tobytes() != full.tobytes():
                            identical = False
                            break
                        impulse.putpixel((index, 0), 0)
                    self.assertEqual(wd._matching_bicubic_box(
                        side, size, first, last, start, stop, low, high,
                    ), (low, high) if identical else None)
                    outcomes.add(identical)
        self.assertEqual(outcomes, {True, False})

    def test_packing_impulses_too_close_can_hide_a_coefficient_error(self):
        side, size, start, stop = 181, 36, 67, 114
        first, last = 15, 21
        low, high = 101 / 12, 463 / 12
        bicubic = Image.Resampling.BICUBIC
        # Three rows put sources 77 and 83 together. Their opposing changes cancel.
        with Image.new("I", (side, 3)) as adjacent:
            for index in range(start, stop):
                adjacent.putpixel((index, (index - start) % 3), 1 << 22)
            with adjacent.resize((size, 3), bicubic).crop((first, 0, last, 3)) as full:
                with adjacent.crop((start, 0, stop, 3)) as strip:
                    with strip.resize((last - first, 3), bicubic, box=(low, 0, high, 3)) as cropped:
                        self.assertEqual(full.tobytes(), cropped.tobytes())
        self.assertFalse(wd._matching_bicubic_box(side, size, first, last, start, stop, low, high))

    def test_native_probe_allocates_only_the_relevant_prefix(self):
        side, size = 12003, 448
        case = (side, size, 217, 231, 5773, 6230, 40.953125, 416.046875)
        with patch.object(Image, "new", wraps=Image.new) as allocate:
            self.assertTrue(wd._matching_bicubic_box(*case))
        signed_shapes = [call.args[1] for call in allocate.call_args_list if call.args[0] == "I"]
        self.assertEqual(len(signed_shapes), 1)
        width, rows = signed_shapes[0]
        self.assertLessEqual(6230, width)  # The retained source strip must fit.
        self.assertLess(width, 6300)       # Prefix plus bicubic support.
        self.assertEqual(rows, 116)

    def test_grouped_probe_enforces_both_allocation_limits(self):
        wd._padded_box.cache_clear()
        self.addCleanup(wd._padded_box.cache_clear)
        with patch.object(Image, "new", side_effect=AssertionError("probe allocation exceeded its budget")):
            # The first case exceeds the reference-image budget. In the second,
            # the reference fits but the cropped probe exceeds its own limit.
            for side, size, length in ((54720, 448, 1), (6001, 50, 2500)):
                with self.subTest(side=side):
                    self.assertIsNone(wd._padded_box(side, size, length, True))

    def test_grouped_impulses_certify_a_wider_strip_with_bounded_memory(self):
        side, size, length = 2350, 448, 1101
        box = wd._padded_box(side, size, length, True)
        self.assertIsNotNone(box)
        self.assertGreater(box[3] - box[2], 1024)
        for shape in ((length, side), (side, length)):
            with self.subTest(source=shape), _generated_rgb(shape) as image:
                self.assert_resize_matches(image, size)

    def test_native_weight_certificate_can_accept_a_tight_fractional_band(self):
        wd._padded_box.cache_clear()
        self.addCleanup(wd._padded_box.cache_clear)
        box = wd._padded_box(12000, 448, 24, True)
        self.assertIsNotNone(box)
        self.assertEqual(box[:2], (223, 2))
        self.assertIsNone(wd._padded_box(181, 36, 7, True))
        self.assertIsNone(wd._padded_box(8193, 4096, 1, True))

    def test_certified_nondyadic_boxes_match_full_square_in_both_axes(self):
        for side, size, length in ((300, 112, 5), (1200, 448, 24), (954, 381, 305)):
            box = wd._padded_box(side, size, length, True)
            self.assertIsNotNone(box)
            for shape in ((length, side), (side, length)):
                with self.subTest(source=shape), _generated_rgb(shape) as image:
                    self.assert_resize_matches(image, size)

    def test_adjacent_float_boxes_reduce_safe_two_pixel_bands(self):
        wd._padded_box.cache_clear()
        self.addCleanup(wd._padded_box.cache_clear)
        for side, size, expected in ((11960, 448, 223), (12000, 424, 211)):
            with self.subTest(side=side, size=size):
                first, count, start, stop, low, high = wd._padded_box(side, size, 24, True)
                self.assertEqual((first, count), (expected, 2))
                self.assertEqual(
                    wd._matching_bicubic_box(side, size, first, first + count, start, stop, low, high), (low, high),
                )
        # No neighboring box is accepted in this case; the proven wider band remains.
        self.assertEqual(wd._padded_box(12003, 448, 24, True)[:2], (217, 14))

    def test_crop_search_tries_aligned_band_only_after_a_tight_failure(self):
        for (side, size, length), bands in (
            ((11960, 448, 24), [(223, 225), (217, 231)]),
            ((12000, 424, 24), [(211, 213), (159, 265)]),
            ((181, 36, 7), [(16, 20)]),
            ((32, 16, 1), []),
        ):
            for accepted in (None, *range(len(bands))):
                with self.subTest(side=side, size=size, accepted=accepted):
                    match = None if accepted is None else (0.0, 1.0)
                    responses = [None] * len(bands) if accepted is None else [None] * accepted + [match]
                    with patch.object(wd, "_matching_bicubic_box", side_effect=responses) as probe:
                        result = wd._padded_box.__wrapped__(side, size, length, True)
                    tried = [call.args[2:4] for call in probe.call_args_list]
                    self.assertEqual(tried, bands[:len(responses)])
                    if match is None:
                        self.assertIsNone(result)
                    else:
                        first, last = bands[accepted]
                        self.assertEqual(result[:2], (first, last - first))
                        self.assertEqual(result[-2:], match)

    def test_candidate_search_never_accepts_a_mismatched_probe(self):
        side, size = 133, 36
        first, last, start, stop = 17, 19, 57, 76
        low, high = (first * side - start * size) / size, (last * side - start * size) / size
        self.assertIsNone(wd._matching_bicubic_box(side, size, first, last, start, stop, low, high))
        resize = Image.Image.resize
        targets = []

        def record(image, dimensions, *args, **kwargs):
            if image.mode == "I":
                targets.append(dimensions[0])
            return resize(image, dimensions, *args, **kwargs)

        with patch.object(Image.Image, "resize", record):
            candidate = wd._matching_bicubic_box(side, size, first, last, start, stop, low, high, retry=True)
        self.assertIsNotNone(candidate)
        self.assertEqual(sum(width != last - first for width in targets), 1)
        self.assertLessEqual(targets.count(last - first), 9)
        self.assertEqual(wd._matching_bicubic_box(side, size, first, last, start, stop, *candidate), candidate)
        for shape in ((1, side), (side, 1)):
            with self.subTest(source=shape), _generated_rgb(shape) as image:
                self.assert_resize_matches(image, size)

    def test_native_certificate_falls_back_when_impulse_weights_change(self):
        side, size = 1200, 448
        wd._padded_box.cache_clear()
        self.addCleanup(wd._padded_box.cache_clear)
        with _generated_rgb((24, side)) as image, _full_square_resize(image, size) as expected:
            with patch.object(wd, "_matching_bicubic_box", return_value=None) as check:
                with wd._resize_wd(image, size) as actual:
                    self.assertEqual(actual.tobytes(), expected.tobytes())
                self.assertTrue(check.called)

    def test_nondyadic_geometry_reuses_bounded_probe_cache(self):
        side, size = 1200, 448
        wd._padded_box.cache_clear()
        self.addCleanup(wd._padded_box.cache_clear)
        check = wd._matching_bicubic_box
        with patch.object(wd, "_matching_bicubic_box", wraps=check) as compare:
            for shape in ((24, side), (side, 24)):
                with self.subTest(source=shape), _generated_rgb(shape) as image:
                    self.assert_resize_matches(image, size)
            self.assertGreater(compare.call_count, 0)
            before = compare.call_count
            with _generated_rgb((24, side)) as image:
                self.assert_resize_matches(image, size)
            self.assertEqual(compare.call_count, before)
        self.assertEqual(wd._padded_box.cache_parameters()["maxsize"], 64)

    def test_model_size_portrait_never_allocates_a_full_square(self):
        size = 448
        new_image = Image.new

        def require_strip(mode, dimensions, color=0):
            self.assertNotEqual(dimensions, (side, side), "portrait allocated the full padded square")
            if dimensions[1] == side:
                self.assertLess(dimensions[0], size, "portrait allocated a wide full-height strip")
            return new_image(mode, dimensions, color)

        for side in (3584, 3577):
            with self.subTest(side=side), _generated_rgb((65, side)) as image, _full_square_resize(image, size) as expected:
                with patch.object(Image, "new", require_strip), wd._resize_wd(image, size) as actual:
                    self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_still_image_converts_modes_before_resizing(self):
        with _generated_rgb((17, 6)) as rgb:
            for mode in ("1", "L", "P", "RGB", "RGBA"):
                with self.subTest(mode=mode), rgb.convert(mode) as source, BytesIO() as stream:
                    if mode == "RGBA":
                        source.putalpha(rgb.getchannel("R"))
                        source.putpixel((0, 0), (217, 13, 65, 0))
                    source.save(stream, "PNG")
                    with wd._still_image(stream.getvalue()) as decoded, source.convert("RGB") as expected:
                        self.assertEqual(decoded.mode, "RGB")
                        self.assertEqual(decoded.size, source.size)
                        self.assertEqual(decoded.tobytes(), expected.tobytes())
                        for size in (1, 13, 17, 19):
                            with self.subTest(size=size):
                                self.assert_resize_matches(decoded, size)

    def test_native_rgb_reuses_the_core_and_releases_the_decoder(self):
        import sys

        formats = ("PNG", "JPEG", "BMP") + (("WEBP",) if features.check("webp") else ())
        for format_name in formats:
            with self.subTest(format=format_name), _generated_rgb((257, 256)) as source, BytesIO() as stream:
                source.save(stream, format_name)
                data = stream.getvalue()
                loaded = []

                def track(frame, event, _):
                    if event == "return" and frame.f_code is ImageFile.ImageFile.load.__code__:
                        decoder = frame.f_locals["self"]
                        if decoder.format == format_name and decoder.im is not None:
                            loaded.append((ref(decoder), id(decoder.im)))

                with wd._still_image(data) as copied:
                    profile = sys.getprofile()
                    sys.setprofile(track)
                    try:
                        reused = wd._still_image(data, reuse_rgb=True)
                    finally:
                        sys.setprofile(profile)
                    with reused:
                        self.assertEqual(len(loaded), 1)
                        decoder, core = loaded[0]
                        self.assertIsNone(decoder())
                        self.assertIs(type(reused), Image.Image)
                        self.assertEqual(id(reused.im), core)
                        self.assertEqual((reused.mode, reused.size, reused.info), (copied.mode, copied.size, copied.info))
                        self.assertEqual(reused.tobytes(), copied.tobytes())
                        original = copied.getpixel((0, 0))
                        reused.putpixel((0, 0), tuple(255 - value for value in original))
                        self.assertEqual(copied.getpixel((0, 0)), original)

    def test_native_rgb_copy_threshold_uses_decoded_pixel_count(self):
        import sys

        for shape, expected_copy in (((255, 256), True), ((256, 256), False), ((513, 129), False)):
            with self.subTest(shape=shape), Image.new("RGB", shape, "blue") as source, BytesIO() as stream:
                source.save(stream, "PNG")
                copies = []

                def track(frame, event, _):
                    if event == "call" and frame.f_code is Image.Image.copy.__code__:
                        copies.append(True)

                profile = sys.getprofile()
                sys.setprofile(track)
                try:
                    result = wd._still_image(stream.getvalue(), reuse_rgb=True)
                finally:
                    sys.setprofile(profile)
                with result:
                    self.assertEqual(bool(copies), expected_copy)
                    self.assertEqual(result.tobytes(), source.tobytes())

    def test_rgb_method_replacements_from_pillow_use_the_original_conversion_path(self):
        from types import FunctionType

        native = Image.Image.copy

        def copy(image):
            return image.crop((0, 0, 1, 1))
        with _generated_rgb((257, 256)) as source, BytesIO() as stream:
            source.save(stream, "PNG")
            data = stream.getvalue()

        def outcome(reuse):
            try:
                result = wd._still_image(data, reuse_rgb=reuse)
            except ValueError as error:
                return type(error), error.args, type(error.__cause__), error.__cause__.args
            if isinstance(result, Image.Image):
                with result:
                    return result.mode, result.size, result.tobytes()
            return result

        with Image.new("RGB", (2, 3), "purple") as other:
            # The dynamically built function has the same code name and globals as the original.
            overrides = ((Image.Image, "convert", Image.Image.transpose), (Image.Image, "copy", Image.Image.getbands),
                         (Image.Image, "copy", FunctionType(copy.__code__, native.__globals__)),
                         (Image.Image, "copy", other.copy))
            for owner, name, replacement in overrides:
                with self.subTest(name=name, replacement=replacement.__name__), patch.object(owner, name, replacement):
                    self.assertEqual(outcome(True), outcome(False))
        original_code = native.__code__
        try:
            native.__code__ = copy.__code__
            self.assertEqual(outcome(True), outcome(False))
        finally:
            native.__code__ = original_code
        convert = Image.Image.convert
        defaults = convert.__defaults__
        matrix = (0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0)
        try:
            convert.__defaults__ = (defaults[0], matrix, *defaults[2:])
            self.assertEqual(outcome(True), outcome(False))
        finally:
            convert.__defaults__ = defaults

    def test_wd_import_after_rgb_method_changes_still_runs_the_configured_conversion(self):
        from importlib.util import module_from_spec, spec_from_file_location
        from types import FunctionType

        def fresh_wd():
            spec = spec_from_file_location("vqx._wd_import_test", wd.__file__)
            module = module_from_spec(spec)
            spec.loader.exec_module(module)
            return module

        def convert(image, mode):
            return image.crop((0, 0, 1, 1))

        native = Image.Image.convert
        with _generated_rgb((257, 256)) as source, BytesIO() as stream:
            source.save(stream, "PNG")
            data = stream.getvalue()
        replacement = FunctionType(convert.__code__, native.__globals__)
        with patch.object(Image.Image, "convert", replacement):
            imported = fresh_wd()
            with imported._still_image(data, reuse_rgb=True) as result:
                self.assertEqual(result.size, (1, 1))
        defaults = native.__defaults__
        try:
            native.__defaults__ = (defaults[0], (0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0), *defaults[2:])
            imported = fresh_wd()
            with imported._still_image(data) as reference, imported._still_image(data, reuse_rgb=True) as result:
                self.assertEqual(result.tobytes(), reference.tobytes())
        finally:
            native.__defaults__ = defaults

    def test_equal_pillow_namespaces_do_not_make_a_custom_load_hook_native(self):
        from types import FunctionType

        from PIL import PngImagePlugin

        retained = []
        native = PngImagePlugin.PngImageFile.load_end

        def load_end(image):
            retained.append(image)
            return native(image)

        with Image.new("RGB", (257, 256), "red") as source, BytesIO() as stream:
            source.save(stream, "PNG")
            namespace = native.__globals__.copy()
            self.assertEqual(namespace, native.__globals__)
            self.assertIsNot(namespace, native.__globals__)
            replacement = FunctionType(load_end.__code__, namespace, closure=load_end.__closure__)
            with patch.object(PngImagePlugin.PngImageFile, "load_end", replacement):
                with wd._still_image(stream.getvalue(), reuse_rgb=True) as result:
                    self.assertEqual(len(retained), 1)
                    with retained[0] as decoder:
                        self.assertIsNot(decoder.im, result.im)
                        decoder.putpixel((0, 0), (0, 255, 0))
                        self.assertEqual(result.getpixel((0, 0)), (255, 0, 0))
                    retained[0].close()

    def test_provenance_probe_preserves_stop_iteration_as_the_decode_cause(self):
        native = Image._getdecoder

        class Decoder:
            @property
            def __globals__(self):
                raise StopIteration("decoder globals inspected")

            def __call__(self, *args):
                return native(*args)

        with _generated_rgb((257, 256)) as source, BytesIO() as stream:
            source.save(stream, "PNG")
            with patch.object(Image, "_getdecoder", Decoder()), self.assertRaisesRegex(ValueError, "image data is invalid") as error:
                wd._still_image(stream.getvalue(), reuse_rgb=True)
        self.assertIs(type(error.exception.__cause__), StopIteration)
        self.assertEqual(error.exception.__cause__.args, ("decoder globals inspected",))

    def test_registered_factory_retains_the_copy_even_on_a_native_decoder_type(self):
        from functools import wraps

        with Image.new("RGB", (257, 256), "red") as image, BytesIO() as stream:
            image.save(stream, "JPEG")
            data = stream.getvalue()
        native, accept = Image.OPEN["JPEG"]
        for registered_name, restore in (("JPEG", False), ("PNG", False), ("PNG", True)):
            with self.subTest(registered=registered_name, restores_on_reopen=restore):
                previous = Image.OPEN[registered_name]
                retained = []

                @wraps(native)
                def factory(*args):
                    decoder = native(*args)
                    retained.append(decoder)
                    if restore and len(retained) == 2:
                        Image.OPEN[registered_name] = previous
                    return decoder

                with patch.dict(Image.OPEN, {registered_name: (factory, accept)}):
                    with wd._still_image(data, reuse_rgb=True) as result:
                        self.assertEqual(len(retained), 2)
                        self.assertIsNot(retained[1].im, result.im)
                        expected = result.getpixel((0, 0))
                        retained[1].putpixel((0, 0), (0, 255, 0))
                        self.assertEqual(result.getpixel((0, 0)), expected)
                for decoder in retained:
                    decoder.close()

    def test_registered_pixel_decoder_cannot_share_its_retained_core(self):
        retained = []

        class RawDecoder:
            def __init__(self, *arguments):
                self.decoder = Image.core.raw_decoder(*arguments)

            def __getattr__(self, name):
                return getattr(self.decoder, name)

            def setimage(self, core, *arguments):
                retained.append(core)
                return self.decoder.setimage(core, *arguments)

        with _generated_rgb((257, 256)) as source, BytesIO() as stream:
            source.save(stream, "BMP")
            with patch.dict(Image.DECODERS, raw=RawDecoder), wd._still_image(stream.getvalue(), reuse_rgb=True) as result:
                self.assertEqual(len(retained), 1)
                self.assertIsNot(retained[0], result.im)
                self.assertEqual(result.tobytes(), source.tobytes())

    def test_second_load_error_remains_inside_the_decode_diagnostic(self):
        native = ImageFile.ImageFile.load
        calls = []

        def load(image):
            calls.append(image.format)
            if len(calls) == 2:
                raise OSError("second read from the decoder")
            return native(image)

        with _generated_rgb((257, 256)) as source, BytesIO() as stream:
            source.save(stream, "JPEG")
            with patch.object(ImageFile.ImageFile, "load", load), self.assertRaisesRegex(ValueError, "image data is invalid") as error:
                wd._still_image(stream.getvalue(), reuse_rgb=True)
        self.assertEqual(calls, ["JPEG", "JPEG"])
        self.assertIs(type(error.exception.__cause__), OSError)
        self.assertEqual(error.exception.__cause__.args, ("second read from the decoder",))

    def test_decoder_context_enter_can_retain_the_decoder_independently(self):
        native = ImageFile.ImageFile.__enter__
        entered = []

        def enter(image):
            entered.append(image)
            return native(image)

        with _generated_rgb((257, 256)) as source, BytesIO() as stream:
            source.save(stream, "PNG")
            with patch.object(ImageFile.ImageFile, "__enter__", enter), wd._still_image(stream.getvalue(), reuse_rgb=True) as result:
                self.assertEqual(len(entered), 2)
                initial = result.getpixel((0, 0))
                entered[1].putpixel((0, 0), tuple(255 - channel for channel in initial))
                self.assertEqual(result.getpixel((0, 0)), initial)
            for image in entered:
                image.close()

    def test_decoder_exit_can_mutate_the_decoder_after_a_detached_copy(self):
        native = ImageFile.ImageFile.__exit__
        exits = []
        changed = (0, 255, 0)

        def paint(image, *details):
            exits.append(image.format)
            if len(exits) == 2:
                image.putpixel((0, 0), changed)
            return native(image, *details)

        with Image.new("RGB", (257, 256), "red") as source, BytesIO() as stream:
            source.save(stream, "PNG")
            with patch.object(ImageFile.ImageFile, "__exit__", paint), wd._still_image(stream.getvalue(), reuse_rgb=True) as result:
                self.assertEqual(result.getpixel((0, 0)), (255, 0, 0))
        self.assertEqual(exits, ["PNG", "PNG"])

    def test_still_image_rejects_invalid_and_truncated_data(self):
        with BytesIO() as stream, _generated_rgb((17, 2)) as image:
            image.save(stream, "PNG")
            valid = stream.getvalue()
        for kind, data in (("invalid", b"not an image"), ("truncated", valid[:len(valid) // 2])):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "image data is invalid"):
                wd._still_image(data)

    def test_still_image_rejects_animated_png(self):
        with BytesIO() as stream, Image.new("RGB", (17, 6), "red") as first:
            with Image.new("RGB", first.size, "blue") as second:
                first.save(stream, "PNG", save_all=True, append_images=[second])
            with self.assertRaisesRegex(ValueError, "requires a still image"):
                wd._still_image(stream.getvalue())
