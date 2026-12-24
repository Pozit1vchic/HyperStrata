import {derived} from 'svelte/store';
import {prefs} from './state';
const words:Record<string,[string,string]>={
 find:['Search conversations','Поиск по диалогам'],not_found:['No conversations match','Нет совпадений'],read:['Attach text','Текстовый файл'],
 file_hint:['UTF-8 text or code · 256 KiB/file, 512 KiB total. Files are sent as text to this server.','Текст или код в UTF-8 · 256 КиБ/файл, 512 КиБ всего. Содержимое уйдёт на этот сервер как текст.'],
 bad_file:['Use UTF-8 text/code, up to 256 KiB/file, 512 KiB total, and 8 attachments.','Нужен текст/код UTF-8: до 256 КиБ/файл, 512 КиБ суммарно и не более 8 вложений.'],
 turns:['Recent user turns to send','Последних реплик пользователя в контексте'],all:['All turns','Вся история'],
 history_hint:['Limits only the next request, not saved history or the model’s context size.','Ограничивает следующий запрос, но не удаляет историю и не меняет размер контекста модели.'],
 budget:['Thinking budget','Бюджет рассуждений'],custom:['Custom','Свой лимит'],unlimited:['Unlimited','Без лимита'],limit:['Reasoning tokens','Токены рассуждений'],
 budget_hint:['Custom closes reasoning at a clean token boundary and reserves room for an answer. Unlimited removes only the thinking cap; context and output limits still apply.','Свой лимит закрывает рассуждение на границе токенов и оставляет место ответу. «Без лимита» не снимает ограничения контекста и длины вывода.'],
 unsupported:['No verified controls for this template.','Для этого шаблона управление не подтверждено.'],no_off:['Off is unavailable for this template.','Для этого шаблона режим Off недоступен.'],off:['Off','Выкл.'],
 low:['Low','Низкий'],medium:['Medium','Средний'],high:['High','Высокий'],default:['Model default','По умолчанию'],
 waiting:['Waiting for output','Ожидание вывода'],reasoning:['Reasoning','Рассуждает'],decode:['Writing','Пишет'],status:['Status','Состояние'],
 ready:['Completed','Завершено'],partial:['Interrupted','Прервано'],telemetry:['This response','Этот ответ'],strategy:['Strategy','Стратегия'],
 in:['Input','Вход'],out:['Output','Выход'],think_count:['Reasoning tokens','Токены рассуждений'],visible:['Answer text¹','Текст ответа¹'],
 rt:['Reasoning delivery','Доставка рассуждений'],rate:['Delivery rate ≈','Скорость доставки ≈'],network:['First visible delta','Первая дельта'],
 details:['Timing details','Подробнее о замере'],exact:['Decode/prefill: native counters. TTFT: engine queue → first token. Delivery: browser clock, first to last reasoning delta; rate is an estimate, not GPU speed. ¹Tokenized visible answer only. N/A means not reported.','Decode/prefill: счётчики движка. TTFT: от очереди движка до первого токена. Доставка: часы браузера между первой и последней дельтой рассуждения, это не скорость GPU. ¹Повторная токенизация видимого текста. N/A означает, что измерения нет.'],
 linked:['Branched conversation','Ветка диалога'],branch_tip:['View parent conversation','Открыть исходный диалог'],role:['Local conversation','Локальный диалог'],search_hint:['Titles, messages and attachment names','Названия, сообщения и имена вложений'],turn:['turns','реплик'],mixed_stream:['Unexpected stream identity; response interrupted.','Поток сменил идентификатор; ответ прерван.'],tools:['Generation controls','Настройки генерации'],layers:['Conversation context','Контекст диалога'],
};
export const ct=derived(prefs,p=>(k:string)=>words[k]?.[p.language==='ru'?1:0]??k);
