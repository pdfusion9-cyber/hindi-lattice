package ai.zenteiq.dhir.offline

import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.view.Gravity
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.TextView
import androidx.recyclerview.widget.RecyclerView

data class ChatMessage(
    val text: String,
    val fromUser: Boolean
)

class ChatAdapter(
    private val messages: List<ChatMessage>,
    private val onMessageLongPress: (Int, ChatMessage) -> Unit
) : RecyclerView.Adapter<ChatAdapter.MessageHolder>() {

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): MessageHolder {
        val bubble = TextView(parent.context).apply {
            textSize = 15f
            setTextColor(Color.rgb(241, 245, 249))
            setPadding(dp(parent, 15), dp(parent, 11), dp(parent, 15), dp(parent, 11))
            setTextIsSelectable(true)
            maxWidth = dp(parent, 310)
            background = GradientDrawable().apply {
                cornerRadius = dp(parent, 20).toFloat()
                setColor(if (viewType == TYPE_USER) Color.rgb(36, 79, 82) else Color.rgb(23, 31, 45))
            }
        }
        val frame = FrameLayout(parent.context).apply {
            setPadding(0, dp(parent, 5), 0, dp(parent, 5))
            addView(bubble, FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply {
                gravity = if (viewType == TYPE_USER) Gravity.END else Gravity.START
                leftMargin = dp(parent, 4)
                rightMargin = dp(parent, 4)
            })
        }
        return MessageHolder(frame, bubble)
    }

    override fun onBindViewHolder(holder: MessageHolder, position: Int) {
        val message = messages[position]
        holder.bubble.text = message.text
        holder.bubble.setOnLongClickListener {
            val adapterPosition = holder.bindingAdapterPosition
            if (adapterPosition != RecyclerView.NO_POSITION) {
                onMessageLongPress(adapterPosition, messages[adapterPosition])
            }
            true
        }
        holder.bubble.setOnClickListener(null)
    }

    override fun getItemViewType(position: Int): Int =
        if (messages[position].fromUser) TYPE_USER else TYPE_ASSISTANT

    override fun getItemCount(): Int = messages.size

    class MessageHolder(
        itemView: FrameLayout,
        val bubble: TextView
    ) : RecyclerView.ViewHolder(itemView)

    private fun dp(parent: ViewGroup, value: Int): Int =
        (value * parent.resources.displayMetrics.density).toInt()

    companion object {
        private const val TYPE_USER = 1
        private const val TYPE_ASSISTANT = 2
    }
}