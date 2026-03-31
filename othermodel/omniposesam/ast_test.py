import ast

def find_package_functions_in_file(filename, package_name):
    with open(filename, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read())

    used = set()

    class Visitor(ast.NodeVisitor):
        def visit_Attribute(self, node):
            # 形式：package.function
            if isinstance(node.value, ast.Name) and node.value.id == package_name:
                used.add(node.attr)
            self.generic_visit(node)

        def visit_Call(self, node):
            # 形式：from package import func
            if isinstance(node.func, ast.Name):
                used.add(node.func.id)
            self.generic_visit(node)

    Visitor().visit(tree)
    return used

# 示例：找出某段代码里使用了 cv2 的哪些函数
functions = find_package_functions_in_file("D:/omnipose-main/src/cellpose_omni/utils.py", "omnipose")
print("Used functions:", functions)