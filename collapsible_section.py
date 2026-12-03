"""Reusable nested disclosure controls for the instrument panel."""
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QWidget, QGroupBox, QVBoxLayout, QToolButton, QSizePolicy, QGridLayout

class CollapsibleSection(QWidget):
    """Compact disclosure section used by the long left control panel."""

    def __init__(self, title, content, expanded=False, parent=None):
        super().__init__(parent)
        self.content = content
        self.section_key = title
        if isinstance(content, QGroupBox):
            content.setTitle("")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.toggle = QToolButton()
        self.toggle.setText(title)
        self.toggle.setCheckable(True)
        self.toggle.setChecked(bool(expanded))
        self.toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.toggle.setStyleSheet(
            "QToolButton { text-align: left; font-weight: bold; padding: 6px; "
            "border: 1px solid #b8b8b8; background: #eeeeee; }"
        )
        self.content.setVisible(bool(expanded))
        self.toggle.toggled.connect(self._set_expanded)
        layout.addWidget(self.toggle)
        layout.addWidget(self.content)

    def state_key(self):
        keys = [self.section_key]
        ancestor = self.parentWidget()
        while ancestor is not None:
            if isinstance(ancestor, CollapsibleSection):
                keys.append(ancestor.section_key)
            ancestor = ancestor.parentWidget()
        return "/".join(reversed(keys))

    def _set_expanded(self, expanded):
        self.toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.content.setVisible(expanded)
        self.updateGeometry()


def fold_grid_rows(grid, first, last, title):
    """Move complete rows into a disclosure without rebuilding their controls."""
    content = QWidget()
    inner = QGridLayout(content)
    inner.setColumnStretch(1, 1)
    for index in reversed(range(grid.count())):
        row, col, height, width = grid.getItemPosition(index)
        if first <= row <= last:
            item = grid.takeAt(index)
            if item.widget() is not None:
                inner.addWidget(item.widget(), row-first, col, height, width)
            elif item.layout() is not None:
                inner.addLayout(item.layout(), row-first, col, height, width)
    section = CollapsibleSection(title, content)
    grid.addWidget(section, first, 0, 1, 2)
    return section


def fold_child_groups(root):
    """Wrap existing nested groups, retaining their grid positions and signals."""
    layout = root.layout()
    if layout is None:
        return
    for index in reversed(range(layout.count())):
        item = layout.itemAt(index)
        child = item.widget()
        if child is None:
            continue
        if isinstance(child, CollapsibleSection):
            fold_child_groups(child.content)
            continue
        fold_child_groups(child)
        if isinstance(child, QGroupBox) and child.title():
            pos = layout.getItemPosition(index) if isinstance(layout, QGridLayout) else None
            layout.takeAt(index)
            section = CollapsibleSection(child.title(), child)
            if pos is not None:
                layout.addWidget(section, *pos)
            else:
                layout.insertWidget(index, section)
