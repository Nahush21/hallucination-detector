"""Ten hand-written examples with obvious answers (Step 2 sanity check).
Any real scorer should get all or nearly all of them right at threshold 0.5."""
from .schema import Example

DOC = ("The Eiffel Tower in Paris was completed in 1889 for the World's Fair. "
       "It is 330 metres tall and was designed by the engineering company of Gustave Eiffel. "
       "About 7 million people visit it every year.")

SANITY_EXAMPLES = [
    Example(DOC, "The Eiffel Tower was completed in 1889.", 1, "sanity"),
    Example(DOC, "The Eiffel Tower is in Paris.", 1, "sanity"),
    Example(DOC, "Gustave Eiffel's company designed the tower.", 1, "sanity"),
    Example(DOC, "Roughly seven million people visit the tower annually.", 1, "sanity"),
    Example(DOC, "The tower is 330 metres tall.", 1, "sanity"),
    Example(DOC, "The Eiffel Tower was completed in 1899.", 0, "sanity"),  # date
    Example(DOC, "The Eiffel Tower is in London.", 0, "sanity"),  # entity
    Example(DOC, "The tower is 530 metres tall.", 0, "sanity"),  # number
    Example(DOC, "The tower was not built for the World's Fair.", 0, "sanity"),  # negation
    Example(DOC, "The tower was painted gold in 2010.", 0, "sanity"),  # not in source
]
