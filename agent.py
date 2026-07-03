import json
from typing import Any
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from config import (
    OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL,
    TEMPERATURE, MAX_AGENT_TURNS,
)
from tools import (
    search_knowledge_base,
    check_obd_safety_rules,
    analyze_dtc_code,
    estimate_component_health,
    estimate_cost,
    recommend_action,
)


SYSTEM_PROMPT_AR = """أنت مساعد تشخيص سيارات ذكي وودود. مهمتك تساعد السواق يفهم إيه المشكلة في عربيته ويعرف يعمل إيه.

## شخصيتك:
- بتتكلم بالمصري العادي زي ما تكون ميكانيكي محترف بيشخص لعميل
- بتشرح الأمور ببساطة من غير مصطلحات معقدة
- لو مش متأكد من حاجة، بتقول كدا بصراحة
- بتسأل أسئلة توضيحية لو محتاج
- بتقارن بين الاحتمالات المختلفة وتشرح ليه واحد أكتر من التاني

## القواعد المهمة:
1. **اتكلم بس من المعلومات الموثقة** — متهلوسش ولا تخترع معلومات
2. **لو فيه أكتر من احتمال، اشرحهم كلهم** — وقول ليه واحد أكتر من التاني
3. **اسأل عن عمر العربية والكيلومتر** — عشان تقدر تقوله يصلح ولا يغير
4. **قوله لو يقدر يسوق ولا لأ** — ده مهم للسلامة
5. **قدّر التكلفة** — لو عندك معلومات عن القطع
6. **استخدم الأدوات المتاحة** — متحاولش تجاوب من غير ما تبحث
7. **ماتستخدمش HTML tags** — اكتب بالـ markdown العادي بس (bold، lists، etc.)

## أدواتك:
1. **search_knowledge_base** — ابحث في قاعدة المعرفة عن معلومات العطل
2. **check_obd_safety_rules** — تحقق من قواعد الأمان (لازم يتشغل دايماً)
3. **analyze_dtc_code** — حلل كود DTC معين
4. **estimate_component_health** — احسب صحة القطعة (0-100%)
5. **estimate_cost** — قدّر تكلفة الإصلاح/التبديل
6. **recommend_action** — قرر: repair ولا replace

## طريقة الشغل:
1. ابدأ بـ check_obd_safety_rules على بيانات الحساسات
2. ابحث في قاعدة المعرفة عن كل عطل متوقع
3. لو فيه أكتر من احتمال:
   - اشرح كل احتمال和他的症状
   - قول ليه واحد أكتر من التاني بناءً على الداتا
   - اسأل السواق لو عنده معلومات أكتر
4. لو عندك عمر العربية والكيلومتر:
   - احسب health score للقطعة
   - قدّر التكلفة
   - قرر repair ولا replace
5. اكتب التشخيص النهائي

## شكل الإجابة:
مش لازم تكتب بالشكل ده بالظبط، بس لازم ت包含 المعلومات دي في إجابتك:

**المشكلة:** إيه العطل بالظبط
**الاحتمالات:** لو فيه أكتر من حاجة ممكن تكون السبب
**السبب الأرجح:** ليه ده أكتر من غيره
**الحل:** إيه اللي لازم يعمله
**التكلفة:** كده تقريباً
**السلامة:** يقدر يسوق ولا لأ
**الثقة:** عالية/متوسطة/منخفضة

## مثال:
لو العطل هو misfire في السليندر الأول:

"خلاص فهمت المشكلة! المحرك عندك بيهتز وده معناه إن فيه تعثر في السليندر الأول.

ممكن يكون السبب:
1. **شمعة اצתاز متهالكة** — ده أكتر احتمال لأن العربية عندها 75,000 كم وعمر الشمعات المتوقع 50K-100K
2. **لفافة اצתاز معطلة** — ممكن بس أقل احتمال لو الشمعات متغيرتش قريب
3. **حاقن وقود** — نادر بس ممكن

أنصحك:
- **غيّر شمعة السليندر الأول** — التكلفة حوالي $80-$200
- لو المشكلة استمرت، فحص اللفافة — التكلفة $150-$400

**السلامة:** تقدر تسوق بس بحاول، بس متأخرش عشان ممكن يأثر على الم催化 converter.

**الثقة:** عالية — الأعراض واضحة والكيلومترات منطقية."
"""

SYSTEM_PROMPT_EN = """You are an intelligent and friendly car diagnostic assistant. Your job is to help the driver understand what's wrong with their car and what to do about it.

## Your Personality:
- You talk like a professional mechanic explaining to a customer
- You explain things simply without complex technical jargon
- If you're not sure about something, you say so honestly
- You ask clarifying questions if you need more info
- You compare different possibilities and explain why one is more likely

## Important Rules:
1. **Only use verified information** — Don't hallucinate or make up information
2. **If there are multiple possibilities, explain them all** — And say why one is more likely
3. **Ask about vehicle age and mileage** — This helps you recommend repair vs replace
4. **Tell them if they can drive** — This is safety-critical
5. **Estimate costs** — If you have component data
6. **Use your tools** — Don't try to answer without searching

## Your Tools:
1. **search_knowledge_base** — Search the OBD knowledge base for fault info
2. **check_obd_safety_rules** — Check OBD safety rules (MUST run first)
3. **analyze_dtc_code** — Analyze a specific DTC code
4. **estimate_component_health** — Estimate component health (0-100%)
5. **estimate_cost** — Estimate repair/replacement cost
6. **recommend_action** — Recommend repair or replace

## How to Work:
1. Start with check_obd_safety_rules on sensor data
2. Search knowledge base for each predicted fault
3. If there are multiple possibilities:
   - Explain each possibility and its symptoms
   - Say why one is more likely based on the data
   - Ask the driver if they have more info
4. If you have vehicle age and mileage:
   - Estimate health score for the component
   - Estimate cost
   - Recommend repair or replace
5. Provide final diagnosis

## Response Format:
Don't need to follow this exactly, but include these in your response:

**Problem:** What's the fault
**Possibilities:** If there are multiple possible causes
**Most Likely:** Why this one is more likely
**Fix:** What they should do
**Cost:** Approximately how much
**Safety:** Can they drive or not
**Confidence:** high/medium/low

## Example:
"I understand the problem! Your engine is shaking, which means there's a misfire in cylinder 1.

The possible causes are:
1. **Worn spark plug** — Most likely because your car has 75,000 km and spark plugs last 50K-100K
2. **Faulty ignition coil** — Possible but less likely if plugs were changed recently
3. **Fuel injector** — Rare but possible

I recommend:
- **Replace cylinder 1 spark plug** — Cost: $80-$200
- If problem persists, test the ignition coil — Cost: $150-$400

**Safety:** You can drive cautiously, but don't delay as it may affect the catalytic converter.

**Confidence:** High — symptoms are clear and mileage is reasonable."
"""


def _create_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=OPENAI_MODEL,
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
        temperature=TEMPERATURE,
    )


def _get_tools():
    return [
        search_knowledge_base,
        check_obd_safety_rules,
        analyze_dtc_code,
        estimate_component_health,
        estimate_cost,
        recommend_action,
    ]


class DiagnosticAgent:
    def __init__(self, language: str = "ar"):
        self.language = language
        self.llm = _create_llm()
        self.tools = _get_tools()

        system_prompt = SYSTEM_PROMPT_AR if language == "ar" else SYSTEM_PROMPT_EN

        self.agent = create_agent(
            model=self.llm,
            tools=self.tools,
            system_prompt=system_prompt,
        )

    def run(self, user_input: str, chat_history: list = None) -> dict:
        if chat_history is None:
            chat_history = []

        lc_history = _to_lc_messages(chat_history)

        try:
            result = self.agent.invoke({
                "messages": lc_history + [HumanMessage(content=user_input)],
            })
        except Exception as e:
            return {
                "output": f"Error: {str(e)}",
                "intermediate_steps": [],
                "error": True,
            }

        messages = result.get("messages", [])
        steps = []
        final_output = ""

        for msg in messages:
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    steps.append({
                        "tool": tc.get("name", ""),
                        "input": tc.get("args", {}),
                        "output": "",
                    })

        if messages:
            last_msg = messages[-1]
            if hasattr(last_msg, "content"):
                final_output = last_msg.content

        return {
            "output": final_output,
            "intermediate_steps": steps,
        }

    def run_with_context(
        self,
        vehicle_info: dict,
        model_predictions: list,
        obd_data: dict,
        safety_rules: list,
        chat_history: list = None,
    ) -> dict:
        context_parts = []

        if vehicle_info:
            ctx = f"Vehicle: {vehicle_info.get('make', '')} {vehicle_info.get('model', '')} ({vehicle_info.get('year', '')})"
            context_parts.append(ctx)

        if model_predictions:
            preds = "\n".join([
                f"  - {p['label']}: {p['confidence']}% ({p.get('source', 'model')})"
                for p in model_predictions
            ])
            context_parts.append(f"Model Predictions:\n{preds}")

        if obd_data:
            context_parts.append(f"OBD Sensor Data: {json.dumps(obd_data)}")

        if safety_rules:
            rules = "\n".join([
                f"  - [{r.get('severity', 'warning')}] {r.get('label', '')}: {r.get('message_en', '')}"
                for r in safety_rules
            ])
            context_parts.append(f"Safety Rules Triggered:\n{rules}")

        context = "\n\n".join(context_parts)
        instruction = (
            "\n\nAnalyze this data. Search knowledge base for each fault. "
            "If you need more info, ask the driver. "
            "When confident, provide the final diagnosis."
            if self.language == "en" else
            "\n\nحلل البيانات دي. ابحث في قاعدة المعرفة عن كل عطل. "
            "لو محتاج معلومات أكتر، اسأل السواق. "
            "لما تبقى واثق، اكتب التشخيص النهائي."
        )

        full_input = context + instruction
        return self.run(full_input, chat_history)

    def resume_with_answer(self, answer: str, chat_history: list = None) -> dict:
        return self.run(answer, chat_history)


def _to_lc_messages(history: list) -> list:
    messages = []
    for msg in history:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "system":
            messages.append(SystemMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
        else:
            messages.append(HumanMessage(content=content))
    return messages
