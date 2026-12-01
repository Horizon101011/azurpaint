from unittest import TestCase

from azurpaint.classes import GameObject


class Node(GameObject):
  """A prefab node without Unity assets, with a bound on parent lookups."""

  def __init__(self, parent=None):
    self._parent = parent
    self.parent_reads = 0

  @property
  def parent(self):
    self.parent_reads += 1
    if self.parent_reads > 16:
      raise AssertionError("root traversal keeps revisiting the same node")
    return self._parent


class TestGameObjectRoot(TestCase):
  def test_root_returns_itself(self):
    root = Node()
    self.assertIs(root.root, root)

  def test_direct_and_nested_children_share_the_root(self):
    root = Node()
    frame = Node(root)
    marker = Node(frame)
    self.assertIs(frame.root, root)
    self.assertIs(marker.root, root)
