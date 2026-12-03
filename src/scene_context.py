"""Paired prompts for spotting everyday footage that resembles a film."""

STREET_PROMPTS = (
    "a dashcam video recorded through a windshield",
    "a tourist walking through city streets",
    "a street view recording of traffic and buildings",
    "footage of a busy intersection in the city",
    "a daytime drive on a highway",
    "cars passing on a road at night",
    "a walking tour of a city",
    "a rainy street filmed from a car",
    "a train arriving at a station",
    "a public bus on a city street",
    "a travel vlog showing a famous building",
    "an aerial view of a city skyline",
)

OBJECT_PROMPTS = (
    "a close-up of a small handmade toy",
    "a stuffed animal or plush toy on a blanket",
    "a crocheted toy character made of yarn",
    "someone holding a small doll in their hand",
    "a photo of a toy figurine in a room",
    "a plastic toy on a table",
    "a close up of a collectible action figure",
    "someone showing a toy to the camera",
    "a tutorial for making a toy by hand",
    "a small handmade character doll",
    "a toy in a box on a shelf",
    "a small character figure on display",
)

CHARACTER_PROMPTS = (
    "a scene from a fantasy film",
    "a still from a movie with a fictional creature",
    "a close-up of a character from a movie",
    "a scene from an animated movie",
    "a movie with puppets playing characters",
    "a scene from a science-fiction movie",
    "a cartoon scene from a TV series",
    "a dramatic shot of an actor in a movie",
    "a scene from a feature film",
    "an alien character in a science fiction film",
    "a scene from a stop motion animation film",
    "a scene in a TV show",
)


def preferred(prompts, vector, minimum, average):
    """Compare the best three descriptions per group inside each encoder."""
    import numpy as np
    if prompts is None:
        return False
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        scores = prompts @ vector
    if not np.isfinite(scores).all():
        return False
    strongest = np.partition(scores, -3, axis=-1)[..., -3:].mean(axis=-1)
    margins = strongest[:, 1] - strongest[:, 0]
    return bool(margins.min() >= minimum and margins.mean() >= average)
