from collections.abc import Generator
from typing import Any
import tempfile
import os

from dify_plugin import Tool
from dify_plugin.entities.tool import ToolInvokeMessage
from dify_plugin.entities.model.llm import LLMModelConfig
from dify_plugin.entities.model.message import SystemPromptMessage,UserPromptMessage
from markitdown import MarkItDown


class CatlogTool(Tool):
    def _invoke(self, tool_parameters: dict[str, Any]) -> Generator[ToolInvokeMessage, None, None]:
        """
        Invoke the tool to process files, convert them to markdown, and generate a catalog using an LLM.
        """
        files = tool_parameters.get('files', [])

        if not files:
            yield self.create_text_message("No files provided.")
            return

        # 1. Process all files and collect their text content
        all_text_content = []
        for file in files:
            try:
                file_extension = file.extension or '.tmp'
                with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as temp_file:
                    temp_file.write(file.blob)
                    temp_file_path = temp_file.name

                try:
                    md = MarkItDown()
                    result = md.convert(temp_file_path)
                    if result and hasattr(result, 'text_content'):
                        all_text_content.append(result.text_content)
                    else:
                        yield self.create_text_message(f"Warning: Could not convert {file.filename}.")
                finally:
                    if os.path.exists(temp_file_path):
                        os.unlink(temp_file_path)
            except Exception as e:
                yield self.create_text_message(f"Error processing file {file.filename}: {e}")
        
        if not all_text_content:
            yield self.create_text_message("Failed to extract any content from the provided files.")
            return

        combined_content = "\n\n---\n\n".join(all_text_content)

        # 2. Invoke LLM to process the combined content
        modle_info = tool_parameters.get('chat_model')
        
        system_prompt = """
你现在是一个专业的、严格遵循指令的文档结构分析师。请根据我提供的幻灯片文本内容，完成以下任务：

1.  **识别一级标题**：以标记为“目 录”的幻灯片为基础，确定所有一级标题。
一级标题仅在“目录”幻灯片中定义和输出。在“目录”幻灯片之后，直到下一个“目录”幻灯片出现之前，所有其他幻灯片的标题都属于该一级标题下的二级标题。

2.  **构建层级关系**：
    * **严格遵守顺序**：这是最重要的规则。你必须严格按照幻灯片的出现顺序来构建目录。当找到一个二级标题时，它必须归属于在它文本位置之前出现的、最近的那个一级标题。
    * **禁止重新排序**：绝对禁止根据你对内容的语义理解来重新组织或调整任何标题的顺序。输出的目录顺序必须与原文幻灯片的顺序完全一致。
    * **提取范围**：只提取一级和二级标题。如果幻灯片中出现更深层级的标题（如三级），请忽略它们。
      确保每一个幻灯片最多只生成一个标题

3.  **格式化输出**：
    * 严格使用Markdown的标题层级进行输出（一级标题使用`#`，二级标题使用`##`）。
    * 标题前必须加上正确的层级序号（例如：1. / 1.1, 1.2 / 2. / 2.1 等）。

4.  **内容一致性**：所找到的标题必须和原文一致，禁止篡改。

5.  **最终输出要求**：你的最终回复**只能包含**这个Markdown格式的目录，禁止添加任何额外的解释、说明、引言或总结。
"""

        try:
            response = self.session.model.llm.invoke(
                model_config=LLMModelConfig(
                    provider=modle_info.get('provider'),
                    model=modle_info.get('model'),
                    mode=modle_info.get('mode'),
                    completion_params=modle_info.get('completion_params')
                ),
                prompt_messages=[
                    SystemPromptMessage(content=system_prompt),
                    UserPromptMessage(content=combined_content)
                ],
                stream=False
            )
            
            # 3. Yield the final result from the LLM
            yield self.create_text_message(response.message.content)

        except Exception as e:
            yield self.create_text_message(f"Error invoking LLM: {e}")
